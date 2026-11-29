"""Test reusable typed activation slots against cached and retrieved text."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import statistics

import numpy as np
import torch

from command_context_bottleneck import HOLDERS, model_for, tokenizer_for
from command_semantics import OUT, SEED
from diagnose_context_transfer import observer
from reproduce_platos_key import alignment
from reproduce_subject_span_swap import pack_spans, read_spans

TOWNS = ("Maple","Pine","Birch","Cedar","Elm","Oak")
ROUTES = ("Echo","Lima","Bravo","Delta","Romeo","Sierra")
KEYS = TOWNS + ROUTES
RANK = 8
OUTPUT = OUT/"results_reusable_context_bank.json"
DEMO = ("Example:\nRoute: Mercy\nDestination town: Zebra\n"
        "Zebra director: Hart\n"
        "Question: Who directs the destination town for route Mercy?\nDirector: Hart")


def exhibit(directors,routes):
    return ["Current directors, year 2040:",
            *[f"{town} director: {director}" for town,director in zip(TOWNS,directors)],
            "Route destinations, year 2040:",
            *[f"{route} destination: {town}" for route,town in zip(ROUTES,routes)]]


def packet(rng,directors,routes):
    # Entries are interleaved with irrelevant paragraphs of the same lengths
    # in both donor arms. Their values are independent of the answer layouts.
    names = ("Waterford","Millport","Riverside","Crestwood","Palmdale","Whitestone")
    topics = ("bridge maintenance","park fencing","road signs","snow clearance",
              "drainage checks","street lighting","tree inventories","supply storage")
    lines = exhibit(directors,routes)
    rng_state = rng.getstate()
    noise = []
    for i in range(16):
        topic = rng.choice(topics)
        city = rng.choice(names)
        noise.append(f"Note {i+1}: The {city} committee discussed {topic}. "
                     "The clerk recorded no decision at this meeting and the item remains on the agenda.")
    rng.setstate(rng_state)
    mixed = [*noise[:4],*lines[:7],*noise[4:12],*lines[7:],*noise[12:]]
    return "Civic bulletin for year 2040\n\n" + "\n".join(mixed)


def retrieve_records(document,subject,kind):
    rows = document.splitlines()
    if kind=="join":
        route = next(line for line in rows if line.startswith(f"{subject} destination: "))
        town = route.split(": ",1)[1]
        evidence = [route]
    else:
        town,evidence = subject,[]
    evidence.append(next(line for line in rows if line.startswith(f"{town} director: ")))
    return "Retrieved records:\n" + "\n".join(evidence)


def build_data():
    rng = random.Random(SEED+902)
    cases=[]
    for pair in range(14):
        a = rng.sample(HOLDERS,len(HOLDERS))
        routes_a = rng.sample(TOWNS,len(TOWNS))
        # Shift both tables while forcing every direct and joined answer to
        # differ between A and B.
        b = a[1:]+a[:1]
        routes_b = [TOWNS[(TOWNS.index(t)+1)%len(TOWNS)] for t in routes_a]
        rng.seed(rng.randrange(10**9))
        papers=[packet(rng,h,r) for h,r in ((a,routes_a),(b,routes_b))]
        questions=[]
        for kind,items in (("direct",rng.sample(TOWNS,3)),("join",rng.sample(ROUTES,3))):
            for item in items:
                route_idx = ROUTES.index(item) if kind=="join" else None
                towns=[item,item] if kind=="direct" else [routes_a[route_idx],routes_b[route_idx]]
                targets=[h[TOWNS.index(t)] for h,t in zip((a,b),towns)]
                wording=(f"Question: Who is the director of {item} in 2040?\nDirector:" if kind=="direct"
                         else f"Question: Who directs the destination town for route {item}?\nDirector:")
                snippets=[retrieve_records(doc,item,kind) for doc in papers]
                questions.append({"kind":kind,"subject":item,"text":wording,"targets":targets,
                                  "excerpts":snippets})
        cases.append({
            "id":pair,"split":"train" if pair<6 else "test",
            "papers":papers,"compact":["\n".join(exhibit(h,r)) for h,r in ((a,routes_a),(b,routes_b))],
            "blank":"\n".join(exhibit(["unknown"]*6,["unknown"]*6)),
            "values":[a+routes_a,b+routes_b],"questions":questions,
        })
    return cases


def wrapped(prefix,question):
    return prefix+"\n\n"+DEMO+"\n\n"+question["text"]


def clarified_prompt(records,question):
    if question["kind"]=="direct":
        procedure="Find the director row for the named town."
        example=("Zebra director: Hart\n"
                 "Question: Who is the director of Zebra in 2040?\nDirector: Hart")
    else:
        procedure=("First find the destination town in the named route's destination row. "
                   "Then find that town's director row. Return the director's surname.")
        example=("Zebra director: Hart\nMercy destination: Zebra\n"
                 "Question: Who directs the destination town for route Mercy?\nDirector: Hart")
    return ("Use only the records under BULLETIN. "
            +procedure+" Answer with exactly one surname and no explanation.\n\n"
            +"EXAMPLE\n"+example+"\n\nBULLETIN\n"+records+"\nEND BULLETIN\n\n"+question["text"])


def encode_table(tokenizer,text):
    prompt=tokenizer.encode(text,add_special_tokens=False)
    slots=[]
    for i,key in enumerate(KEYS):
        field="director" if i<6 else "destination"
        m=re.search(rf"^{re.escape(key)} {field}: (\w+)",text,re.MULTILINE)
        assert m is not None,(key,text)
        a,b=m.span(1)
        found=[j for j,(s,e) in enumerate(prompt.offsets) if s<b and e>a]
        assert len(found)==1,(key,text,found)
        slots.append(found[0])
    return prompt.ids,slots


def capture(directory,key,field,artifact):
    tokenizer=tokenizer_for(key)
    rows=build_data()
    encoded=[encode_table(tokenizer,paper) for row in rows for paper in row[field]]
    model=model_for(key)
    argument={"capture_layer":(0,)} if key=="qwen15" else {"capture_layers":(0,)}
    _,_,states=model.score([p for p,_ in encoded],[s for _,s in encoded],
                            [[0]]*len(encoded),capture_only=True,**argument)
    pack_spans(directory/f"{artifact}.npz",states[0])
    print(f"{key}: captured {len(encoded)} {field} tables before any question",flush=True)


def fit(directory):
    n=2*sum(c["split"]=="train" for c in build_data())
    source,target=(np.asarray(read_spans(directory/f"{key}.npz")).astype("float64")
                   for key in ("qwen15","qwen7"))
    full,compressed=[],[]
    for part in (slice(0,6),slice(6,12)):
        x,y=source[:,part],target[:,part]
        train=x[:n].reshape(-1,x.shape[-1])
        mapper=alignment(train,y[:n].reshape(-1,y.shape[-1]))
        mean=train.mean(axis=0)
        _,_,vt=np.linalg.svd(train-mean,full_matrices=False)
        basis=vt[:RANK].T
        wire=((x-mean)@basis).astype("float16")
        reconstructed=wire.astype("float64")@basis.T+mean
        full.append(mapper(x.reshape(-1,x.shape[-1])).reshape(*x.shape[:-1],y.shape[-1]))
        compressed.append(mapper(reconstructed.reshape(-1,x.shape[-1])).reshape(*x.shape[:-1],y.shape[-1]))
    pack_spans(directory/"raw.npz",np.concatenate(full,axis=1).astype("float32"))
    pack_spans(directory/"pca.npz",np.concatenate(compressed,axis=1).astype("float32"))


def fit_size_controls(directory):
    n=2*sum(c["split"]=="train" for c in build_data())
    small,large,target=[np.asarray(read_spans(directory/f"{key}.npz"))
                        for key in ("qwen15","qwen7_papers","qwen15_compact")]
    pack_spans(directory/"small_small.npz",small)
    pack_spans(directory/"large_large.npz",large)
    mapped=[]
    for part in (slice(0,6),slice(6,12)):
        a,b = [x[:,part].astype("float64") for x in (large,target)]
        mapper=alignment(a[:n].reshape(-1,a.shape[-1]),b[:n].reshape(-1,b.shape[-1]))
        mapped.append(mapper(a.reshape(-1,a.shape[-1])).reshape(*a.shape[:-1],b.shape[-1]))
    pack_spans(directory/"large_small.npz",np.concatenate(mapped,axis=1).astype("float32"))


def prediction(tokenizer,token,lp,previous):
    p=observer(tokenizer,token,lp)
    p["candidate"]=HOLDERS[int(np.argmax(lp))]
    p["tokens"]=previous
    return p


def score_tables(directory,stage):
    small=stage.startswith("qwen15_")
    key="qwen15" if small else "qwen7"
    tokenizer=tokenizer_for(key)
    pilot=stage=="qwen7_pilot"
    cases=[c for c in build_data() if c["split"]==("train" if pilot else "test")]
    if pilot:
        cases=cases[:2]
    labels=[tokenizer.encode("Director: "+s,add_special_tokens=False).ids[-1] for s in HOLDERS]
    prefix=tokenizer.encode("Director:",add_special_tokens=False).ids
    assert all(tokenizer.encode("Director: "+s,add_special_tokens=False).ids[:-1]==prefix for s in HOLDERS)
    jobs=[]
    if pilot:
        methods=("written","excerpt")
    elif stage=="qwen15_reasoning":
        methods=("small_written",)
    elif stage=="qwen15_excerpt":
        methods=("small_excerpt",)
    elif stage=="qwen15_direct_baselines":
        methods=("small_direct_only","small_full_direct")
    elif stage=="qwen7_direct_baseline":
        methods=("large_direct_only",)
    elif stage=="qwen15_join_baselines":
        methods=("small_join_tables","small_full_join")
    elif stage=="qwen7_join_baseline":
        methods=("large_join_tables",)
    elif stage=="qwen15_clarified":
        methods=("small_clear_full","small_clear_written")
    elif stage=="qwen7_clarified":
        methods=("large_clear_full","large_clear_written","large_clear_transfer")
    elif stage=="qwen15_size_bank":
        methods=("small_small","large_small")
    elif stage=="qwen7_size_bank":
        methods=("large_large",)
    elif stage=="qwen7_full":
        methods=("full",)
    elif stage=="qwen7_controls":
        methods=("written","excerpt","blank")
    else:
        methods=("raw","pca","only_directors")
    for method in methods:
        clarify="_clear_" in method
        source_method={"small_clear_full":"full","large_clear_full":"full",
                       "small_clear_written":"written","large_clear_written":"written",
                       "large_clear_transfer":"raw"}.get(method,method)
        director_only=method in ("small_direct_only","large_direct_only")
        join_tables=method in ("small_join_tables","large_join_tables")
        question_kind=("direct" if director_only or method=="small_full_direct" else
                       "join" if join_tables or method in ("only_directors","small_full_join") else None)
        states=read_spans(directory/f"{'raw' if method=='only_directors' else source_method}.npz") if source_method in (
            "raw","pca","only_directors","small_small","large_small","large_large") else None
        mode_results={}
        for batch,case in enumerate(cases):
            for q,question in enumerate(case["questions"]):
                if question_kind and question["kind"]!=question_kind:
                    continue
                for arm in range(2):
                    prefix=({"full":case["papers"],"small_full_direct":case["papers"],
                             "small_full_join":case["papers"],
                             "written":case["compact"],"small_written":case["compact"],
                             "excerpt":question["excerpts"],"small_excerpt":question["excerpts"]}
                            .get(source_method,[case["blank"]]*2))[arm]
                    if director_only:
                        director_rows=case["compact"][arm].splitlines()[:7]
                        text="\n".join(director_rows)+"\n\n"+question["text"]
                    elif join_tables:
                        text=case["compact"][arm]+"\n\n"+question["text"]
                    elif clarify:
                        text=clarified_prompt(prefix,question)
                    else:
                        text=wrapped(prefix,question)
                    if states is not None:
                        ids,slots=encode_table(tokenizer,text)
                        patch=states[case["id"]*2+arm]
                        if method=="only_directors":
                            slots,patch=slots[:6],patch[:6]
                    else:
                        ids=tokenizer.encode(text,add_special_tokens=False).ids
                        slots=[len(ids)-1]
                        patch=None
                    jobs.append(((batch,q,arm),ids,slots,patch))
        # The model streams one block at a time. Smaller long-context batches
        # bound the number of intermediate tokens retained by the worker.
        chunks=({"full":12 if small else 24,"small_full_direct":12,"small_full_join":12}
                .get(source_method,48 if clarify else 96))
        print(f"{method}: scoring {len(jobs)} prompts",flush=True)
        for start in range(0,len(jobs),chunks):
            chunk=jobs[start:start+chunks]
            model=model_for(key)
            args={"patch_layer":0,"replacements":[r[3] for r in chunk]} if states is not None else {}
            _,greedy,extra=model.score([r[1] for r in chunk],[r[2] for r in chunk],
                        [[labels[0]]]*len(chunk),candidate_ids=labels,**args)
            for r,t,p in zip(chunk,greedy,extra["candidate_log_probs"]):
                mode_results[":".join(map(str,r[0]))]=prediction(tokenizer,t,p,len(r[1]))
        if pilot:
            for kind in ("direct","join"):
                rows=[(i,j,q) for i,c in enumerate(cases) for j,q in enumerate(c["questions"]) if q["kind"]==kind]
                print("Pilot",method,kind,sum([mode_results[f"{i}:{j}:{a}"]["greedy"].strip().casefold()
                                             for a in range(2)]==[v.casefold() for v in q["targets"]]
                                             for i,j,q in rows),"/",len(rows),flush=True)
        (directory/f"{'pilot_' if pilot else ''}{method}.json").write_text(json.dumps(mode_results)+"\n")
        jobs.clear()


def summarize(directory):
    test=[c for c in build_data() if c["split"]=="test"]
    tokenizer=tokenizer_for("qwen7")
    required=("full","written","excerpt","blank","raw","pca","only_directors")
    optional=tuple(k for k in ("small_written","small_excerpt","small_small","large_small","large_large",
                               "small_full_direct","small_direct_only","large_direct_only",
                               "small_full_join","small_join_tables","large_join_tables",
                               "small_clear_full","small_clear_written","large_clear_full",
                               "large_clear_written","large_clear_transfer")
                   if (directory/f"{k}.json").exists())
    names=required+optional
    methods={k:json.loads((directory/f"{k}.json").read_text()) for k in names}
    rows=[]
    for i,c in enumerate(test):
        for j,q in enumerate(c["questions"]):
            preds={k:[v[f"{i}:{j}:{arm}"] for arm in range(2)] for k,v in methods.items()
                   if f"{i}:{j}:0" in v}
            rows.append({**q,"document_pair":c["id"],"predictions":preds})
    result={}
    for kind in ("direct","join","all"):
        subset=[r for r in rows if kind=="all" or r["kind"]==kind]
        result[kind]={}
        for k in names:
            selected=[r for r in subset if k in r["predictions"]]
            if not selected:
                continue
            data={"paired_n":len(selected)}
            for metric in ("greedy","candidate"):
                is_correct=lambda p,y:p[metric].strip().casefold()==y.casefold()
                data[metric]={"paired":sum(all(is_correct(p,y) for p,y in zip(r["predictions"][k],r["targets"])) for r in selected),
                              "individual":sum(is_correct(p,y) for r in selected for p,y in zip(r["predictions"][k],r["targets"])),
                              "individual_n":2*len(selected)}
            data["literal_agreement"]=sum(p["greedy"].strip()==t["greedy"].strip() for r in selected
                for p,t in zip(r["predictions"][k],r["predictions"]["written"]))
            data["mean_tokens"]=statistics.mean(p["tokens"] for r in selected for p in r["predictions"][k])
            result[kind][k]=data
    cost={}
    q_count=len(test[0]["questions"])
    for k in ("full","written","excerpt","raw","pca"):
        prefill_no_cache=statistics.mean(sum(r["predictions"][k][arm]["tokens"] for r in rows if r["document_pair"]==c["id"])
                                         for c in test for arm in range(2))
        if k=="excerpt":
            # The excerpts vary by query. Count each complete excerpt prefill.
            prefill_cached=prefill_no_cache
        else:
            field={"full":"papers","written":"compact"}.get(k)
            # Cache through the prefix and fixed demo only.
            prefix_lengths=[len(tokenizer.encode((c[field][arm] if field else c["blank"])+"\n\n"+DEMO,
                                                 add_special_tokens=False).ids) for c in test for arm in range(2)]
            prefill_cached=prefill_no_cache-(q_count-1)*statistics.mean(prefix_lengths)
        cost[k]={"large_prefill_uncached":prefill_no_cache,"large_prefill_cached":prefill_cached,
                 "large_past_positions_per_decode_token":result["all"][k]["mean_tokens"],
                 "mean_questions_per_document":q_count}
    donor_tokenizer=tokenizer_for("qwen15")
    donor_tokens=statistics.mean(len(donor_tokenizer.encode(p,add_special_tokens=False).ids)
                                 for c in test for p in c["papers"])
    raw={"summary":result,"token_costs":cost,"donor_tokens_once":donor_tokens,"rank":RANK,
         "documents":test,"questions":rows}
    OUTPUT.write_text(json.dumps(raw,indent=2)+"\n")
    for mode,data in result["all"].items():
        print(f"{mode}: {data['greedy']['paired']}/{data['paired_n']} paired greedy hits",flush=True)
    print("Serving tokens",cost,"donor tokens",donor_tokens,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True)
    parser.add_argument("--checkpoint-dir",type=Path,required=True)
    args=parser.parse_args()
    directory=args.checkpoint_dir
    torch.set_num_threads(3)
    stage=args.stage
    if stage=="fit":
        fit(directory)
    elif stage=="fit_size":
        fit_size_controls(directory)
    elif stage=="summarize":
        summarize(directory)
    elif stage.startswith("capture_"):
        if stage.endswith("qwen15"):
            torch.mps.set_per_process_memory_fraction(.15)
        capture(directory,*{
            "capture_qwen15":("qwen15","papers","qwen15"),
            "capture_qwen7":("qwen7","compact","qwen7"),
            "capture_large_source_qwen7":("qwen7","papers","qwen7_papers"),
            "capture_small_target_qwen15":("qwen15","compact","qwen15_compact"),
        }[stage])
    else:
        if stage.startswith("qwen15_"):
            torch.mps.set_per_process_memory_fraction(.15)
        score_tables(directory,stage)


if __name__=="__main__":
    main()
