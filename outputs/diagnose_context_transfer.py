"""Diagnose small-to-large transfer and test a targeted factual update."""
import argparse
import json
from pathlib import Path
import random
import re

import numpy as np
import torch

import command_context_bottleneck as bench
import command_shared_dictionary as lookup
from command_semantics import OUT, SEED, WORK
from reproduce_platos_key import alignment
from reproduce_subject_span_swap import pack_spans, read_spans

CONTEXT = WORK/"command_context_bottleneck_structured_checkpoints"
LOOKUP = WORK/"command_shared_dictionary_checkpoints"
ARTIFACT = OUT/"results_context_transfer_diagnostics.json"
SLOT_LAYERS = (0,7)


def observer(tokenizer, token, logp):
    return {"greedy":tokenizer.decode([int(token)]),"token_id":int(token),"logp":logp.tolist()}


def score_inputs(key,tokenizer,inputs,positions,labels,**options):
    result,states = [],{}
    for start in range(0,len(inputs),72):
        s = slice(start,start+72)
        group = dict(options)
        if "replacements" in group:
            group["replacements"] = group["replacements"][s]
        tokens,extras = bench.score_model(key,inputs[s],positions[s],labels,**group)
        result.extend(observer(tokenizer,t,lp) for t,lp in zip(tokens,extras["candidate_log_probs"]))
        for k,v in extras.items():
            if isinstance(k,int):
                states.setdefault(k,[]).extend(v)
    return result,states


def persist(directory,name,result):
    path = directory/f"{name}.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    keys = ("audit","native_qwen7","lookup_qwen7","slot_qwen7")
    report={k:json.loads(v.read_text()) for k in keys if (v:=directory/f"{k}.json").exists()}
    ARTIFACT.write_text(json.dumps(report,indent=2)+"\n")


def context_rows():
    assert bench.STRUCTURED,"Enable the cached structured benchmark"
    texts,cases=bench.dataset()
    return texts,cases,{t:i for i,t in enumerate(texts)}


def additive_readout(directory):
    _,cases,index = context_rows()
    known = json.loads((OUT/"results_command_context_bottleneck_structured.json").read_text())
    old = known["records"]
    source = np.asarray(read_spans(CONTEXT/"qwen15_27.npz"))[:,-1].astype("float64")
    records = []
    for task in ("commands","temporal","procedural"):
        train=[c for c in cases if c["task"]==task and c["split"]=="train"]
        test=[r for r in old if r["task"]==task]
        choices=train[0]["choices"]
        x = np.array([source[index[t]]-source[index[c["short"]]] for c in train for t in c["full"]])
        y = np.eye(len(choices))[[choices.index(label) for c in train for label in c["targets"]]]
        center=x.mean(axis=0)
        x-=center
        gram=x@x.T
        penalty=.1*np.trace(gram)/len(gram)
        readout=x.T@np.linalg.solve(gram+penalty*np.eye(len(gram)),y-y.mean(axis=0))
        for r in test:
            scores=[(source[index[t]]-source[index[r["short"]]]-center)@readout+y.mean(axis=0) for t in r["full"]]
            chooser=[choices[v.argmax()] for v in scores]
            updated={**r,"decoded_from_state":chooser}
            records.append(updated)
    counts={}
    for task in ("commands","temporal","procedural"):
        selected=[r for r in records if r["task"]==task]
        entry={"n":len(selected),"supervised_readout":sum(r["decoded_from_state"]==r["targets"] for r in selected)}
        for name in selected[0]["predictions"]:
            arms=[r["predictions"][name] for r in selected]
            row={"same_greedy":sum(a[0]["token_id"]==a[1]["token_id"] for a in arms),
                 "same_candidate":sum(a[0]["candidate"]==a[1]["candidate"] for a in arms),
                 "off_list":sum(v["greedy"].strip().casefold() not in {k.casefold() for k in selected[0]["choices"]}
                                for a in arms for v in a)}
            if task=="temporal":
                row["old_answer"]=sum(v["greedy"].strip().casefold()==
                    re.search(r"director was (\w+)\.",r["short"])[1].casefold()
                    for a,r in zip(arms,selected) for v in a)
            entry[name]=row
        counts[task]=entry
    persist(directory,"audit",{"error_counts":counts,"readout_predictions":[
        {k:r[k] for k in ("task","pair","question_index","targets","decoded_from_state")} for r in records]})
    print(counts,flush=True)


def native_control(directory):
    texts,cases,index=context_rows()
    test=[c for c in cases if c["split"]=="test"]
    encoding=bench.encode("qwen7",texts)
    all_results={}
    for layer,site,ref in ((15,slice(0,-1),"anchors"),(22,slice(-1,None),"full")):
        states=read_spans(CONTEXT/f"qwen7_{layer}.npz")
        requests=[((i,arm),index[c["short"]],site,states[index[t]][site])
                  for i,c in enumerate(test) for arm,t in enumerate(c[ref])]
        all_results[f"native_block_{layer+1}"]=bench.outputs_for("qwen7",encoding,requests,layer)
    records=[{**c,"predictions":{tag:[bench.outcome(p[i,arm],c["choices"]) for arm in range(2)]
                  for tag,p in all_results.items()}} for i,c in enumerate(test)]
    persist(directory,"native_qwen7",{"summary":bench.summary(records,all_results),"records":records})


def lookup_fit(directory):
    texts,_,train,_=lookup.dataset()
    index={t:i for i,t in enumerate(texts)}
    ids=[index[t] for t in train]
    a,b=[np.asarray(read_spans(LOOKUP/f"{k}_7.npz"))[:,0].astype("float64") for k in ("qwen15","qwen7_mlx")]
    np.save(directory/"lookup_map.npy", alignment(a[ids],b[ids])(a).astype("float32"))


def lookup_control(directory):
    texts,names,_,cases=lookup.dataset()
    tokenizer,prompts,spans,labels=lookup.encode("qwen7_mlx",texts,names)
    idx={t:i for i,t in enumerate(texts)}
    test=[c for c in cases if c["split"]=="test"]
    baseline=json.loads((LOOKUP/"qwen7_mlx_ordinary.json").read_text())
    states=np.load(directory/"lookup_map.npy")
    results={}
    for mode in ("shared","conflict"):
        dst=[idx[c["contexts"][mode]["prompt"]] for c in test]
        src=[idx[c["contexts"]["shared"]["literal"]] for c in test]
        preds,_=score_inputs("qwen7",tokenizer,[prompts[j] for j in dst],[[spans[j][0]] for j in dst],
                             labels,patch_layer=7,replacements=[states[j][None,:] for j in src])
        results[mode]={
            "n":len(test),
            "donor":sum(lookup.matches(p,c["source_operation"]) for p,c in zip(preds,test)),
            "recipient_binding":sum(lookup.matches(p,c["changed_operation" if mode=="conflict" else "source_operation"])
                                    for p,c in zip(preds,test)),
            "matches_literal":sum(p["token_id"]==baseline[idx[c["contexts"][mode]["literal"]]]["token_id"]
                                  for p,c in zip(preds,test)),
            "unpatched_donor":sum(lookup.matches(baseline[j],c["source_operation"]) for j,c in zip(dst,test)),
            "predictions":preds,
        }
    persist(directory,"lookup_qwen7",{"blocks":[8,8],"summary":results,"records":test})
    print("Lookup control:",{k:{a:b for a,b in v.items() if a!="predictions"} for k,v in results.items()},flush=True)


def slot_cases():
    rng=random.Random(SEED+533)
    cases=[]
    for case in range(20):
        docs,queries,_=bench.temporal(rng)
        for q,a,b in queries:
            old,question=q.split("\n",1)
            town=re.search(r"2030: (\w+)'s",old)[1]
            def current(value):
                return f"{old}\nCurrent bulletin, year 2040:\nIn {town}, {value} took office as director this year.\n{question}"
            cases.append({"split":"train" if case<8 else "test","pair":case,"targets":[a,b],
                          "town":town,"old":re.search(r"director was (\w+)\.",old)[1],"documents":docs,
                          "neutral":current("unknown"),"literal":[current(k) for k in (a,b)]})
    return cases


def encode_slot(tokenizer,text,town):
    start=re.search(rf"^In {re.escape(town)}, (\w+) (took)",text,re.MULTILINE)
    raw=tokenizer.encode(text,add_special_tokens=False)
    positions=[]
    for group in (1,2):
        lo,hi=start.span(group)
        hits=[i for i,(a,b) in enumerate(raw.offsets) if a<hi and b>lo]
        assert len(hits)==1,(text,group,hits)
        positions.extend(hits)
    return raw.ids,positions


def slots_capture(directory,key):
    tokenizer=bench.tokenizer_for(key)
    data=slot_cases()
    text_key="documents" if key=="qwen15" else "literal"
    encoded=[encode_slot(tokenizer,t,c["town"]) for c in data for t in c[text_key]]
    if key=="qwen15":
        model=bench.model_for(key)
        _,_,states=model.score([p for p,_ in encoded],[s for _,s in encoded],[[0]]*len(encoded),
                                capture_layer=SLOT_LAYERS,capture_only=True)
    else:
        model=bench.model_for(key)
        _,_,states=model.score([p for p,_ in encoded],[s for _,s in encoded],[[0]]*len(encoded),
                                capture_layers=SLOT_LAYERS,capture_only=True)
    for layer,v in states.items():
        pack_spans(directory/f"slot_{key}_{layer}.npz",v)


def slots_fit(directory):
    count=2*sum(c["split"]=="train" for c in slot_cases())
    for layer,pos in ((0,0),(7,1)):
        a,b=[np.asarray(read_spans(directory/f"slot_{k}_{layer}.npz"))[:,pos].astype("float64")
             for k in ("qwen15","qwen7")]
        v=alignment(a[:count],b[:count])(a).astype("float32")
        np.save(directory/f"slot_map_{layer}.npy",v)


def slots_evaluate(directory):
    key="qwen7"
    tokenizer=bench.tokenizer_for(key)
    cases=slot_cases()
    cases_test=[(i,c) for i,c in enumerate(cases) if c["split"]=="test"]
    # All predictions occur after the same final colon.
    lead=tokenizer.encode("Answer:",add_special_tokens=False).ids
    ids=[]
    for label in bench.HOLDERS:
        q=tokenizer.encode("Answer: "+label,add_special_tokens=False).ids
        assert q[:-1]==lead
        ids.append(q[-1])
    neutral=[encode_slot(tokenizer,c["neutral"],c["town"]) for _,c in cases_test]
    literal=[encode_slot(tokenizer,t,c["town"]) for _,c in cases_test for t in c["literal"]]
    both,_=score_inputs(key,tokenizer,[p for p,_ in neutral]+[p for p,_ in literal],
                        [s for _,s in neutral]+[s for _,s in literal],ids)
    n=len(cases_test)
    methods={"unknown":[[v,v] for v in both[:n]],"written":[both[n+2*i:n+2*i+2] for i in range(n)]}
    for layer,pos,name in ((0,0,"value"),(7,1,"following_token")):
        v=np.load(directory/f"slot_map_{layer}.npy")
        patched,_=score_inputs(key,tokenizer,[p for p,_ in neutral for _ in range(2)],
               [[s[pos]] for _,s in neutral for _ in range(2)],ids,patch_layer=layer,
               replacements=[v[2*i+arm][None,:] for i,_ in cases_test for arm in range(2)])
        methods[name]=[patched[2*i:2*i+2] for i in range(n)]
    summary={}
    for name,answers in methods.items():
        for arm in answers:
            for x in arm:
                x["candidate"]=bench.HOLDERS[np.argmax(x["logp"])]
        summary[name] = {
            "n":n,
            "paired_greedy":sum([v["greedy"].strip() for v in row]==c["targets"] for row,(_,c) in zip(answers,cases_test)),
            "paired_candidate":sum([v["candidate"] for v in row]==c["targets"] for row,(_,c) in zip(answers,cases_test)),
            "tokens":[len(p) for p,_ in neutral],
        }
    records=[{**c,"predictions":{name:v[i] for name,v in methods.items()}} for i,(_,c) in enumerate(cases_test)]
    persist(directory,"slot_qwen7",{"summary":summary,"records":records})
    print("Factual slot:",{k:(v["paired_greedy"],v["paired_candidate"]) for k,v in summary.items()},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True)
    parser.add_argument("--checkpoint-dir",type=Path,required=True)
    args=parser.parse_args()
    directory=args.checkpoint_dir
    torch.set_num_threads(3)
    actions={"audit":additive_readout,"native_qwen7":native_control,"lookup_fit":lookup_fit,
             "lookup_qwen7":lookup_control,"slot_fit":slots_fit,"slot_evaluate_qwen7":slots_evaluate,
             "slot_capture_qwen15":lambda out:slots_capture(out,"qwen15"),
             "slot_capture_qwen7":lambda out:slots_capture(out,"qwen7")}
    if args.stage.endswith("qwen15"):
        torch.mps.set_per_process_memory_fraction(.15)
    actions[args.stage](directory)


if __name__=="__main__":
    main()
