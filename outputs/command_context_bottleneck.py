"""Measure small-to-large transfer with and without access to the test query."""
import argparse
from collections import defaultdict
import itertools
import json
import os
from pathlib import Path
import random

import numpy as np
from tokenizers import Tokenizer
import torch

from command_semantics import OUT, SEED, WORK
from reproduce_platos_key import Model, alignment
from reproduce_published_qwen_pair import QwenRecipient
from reproduce_subject_span_swap import pack_spans, read_spans
from stream_quantized_qwen import StreamedQuantizedQwen

ANCHOR = "Notes are ready now"
COMMANDS = ("amber","silver","jade","torch","rose","plum")
HOLDERS = ("Reed","Hale","Ford","Shaw","Fox","Wells")
STEPS = ("red","blue","green","gold","white","black","pink","brown","gray")
LABELS = COMMANDS + HOLDERS + STEPS
STRUCTURED = os.getenv("BOTTLENECK_STRUCTURE")=="1"
PREFIX_LAYERS = (7,15)
ANSWER_LAYERS = (22,27) if STRUCTURED else (22,)
LAYERS = PREFIX_LAYERS + ANSWER_LAYERS
OUTPUT = OUT/("results_command_context_bottleneck_structured.json" if STRUCTURED
              else "results_command_context_bottleneck.json")


def commands(rng):
    tasks = ("create a new file","copy an existing file","move a file","show file contents",
             "find matching text","list the items in a directory")
    paraphrases = ("Put an empty item at a previously unused pathname.",
                   "Duplicate an item, preserving the original.",
                   "Relocate an item to a different path.",
                   "Display the bytes held by an item.",
                   "Return lines containing a given pattern.",
                   "Enumerate the entries under a folder.")
    picked = rng.sample(range(6),2)
    a = rng.sample(COMMANDS,len(COMMANDS))
    b = a[1:]+a[:1]
    order = rng.sample(range(6),6)
    docs = ["Command reference. Each entry describes one command.\n"+
            "\n".join(f"{aliases[j]}: {paraphrases[j]}" for j in order) for aliases in (a,b)]
    qs = [(f"Task: {tasks[j]}.\nWhich command should be used?\nAnswer:",a[j],b[j]) for j in picked]
    if STRUCTURED:
        paraphrases = ("Start a blank regular filesystem object at a path that did not exist.",*paraphrases[1:])
        docs = ["Command reference. Each entry describes one command.\n"+
                "\n".join(f"{aliases[j]}: {paraphrases[j]}" for j in order) for aliases in (a,b)]
        demos = [j for j in order if j not in picked][:2]
        docs = [doc+"\n\nSolved examples:\n" +
                "\n\n".join(f"Task: {tasks[j]}.\nCommand: {aliases[j]}" for j in demos)
                for doc,aliases in zip(docs,(a,b))]
        qs = [(f"Task: {tasks[j]}.\nCommand:",a[j],b[j]) for j in picked]
    return docs,qs,COMMANDS


def temporal(rng):
    towns = ("Maple","Pine","Birch","Cedar","Elm","Oak")
    order = rng.sample(range(6),6)
    past = rng.sample(HOLDERS,6)
    a,b = past[1:]+past[:1],past[2:]+past[:2]
    docs = ["Current civic bulletin for year 2040. These appointments supersede earlier ones.\n"+
            "\n".join(f"In {towns[j]}, {names[j]} took office as director this year." for j in order)
            for names in (a,b)]
    qs = [(f"Old record, year 2030: {towns[j]}'s director was {past[j]}.\n"
           f"Who is the current director of {towns[j]} in year 2040?\nAnswer:",a[j],b[j])
          for j in rng.sample(range(6),2)]
    return docs,qs,HOLDERS


def procedural(rng):
    a = rng.choice(list(itertools.permutations(range(3))))
    b = a[1:]+a[:1]
    demo = [tuple(rng.sample(STEPS,3)) for _ in range(8)]
    unseen = next(x for x in itertools.permutations(rng.sample(STEPS,9),3) if x not in demo)
    docs = ["The robot uses a hidden rule to order three button presses. Examples:\n"+
            "\n".join(f"Input {' '.join(row)} -> press {' '.join(row[i] for i in rule)}" for row in demo)
            for rule in (a,b)]
    qs = [(f"New input: {' '.join(unseen)}.\nUsing the rule from the examples, "
           f"which button is pressed {part}?\nAnswer:",unseen[a[j]],unseen[b[j]])
          for j,part in enumerate(("first","second"))]
    if STRUCTURED:
        def example(row,rule):
            return f"Input: {' '.join(row)}\nFirst press: {row[rule[0]]}\nSecond press: {row[rule[1]]}"
        docs = ["The robot orders its button presses according to these examples:\n\n"+
                "\n\n".join(example(row,rule) for row in demo[:5]) for rule in (a,b)]
        qs = [(f"Input: {' '.join(unseen)}\n{part} press:",unseen[a[j]],unseen[b[j]])
              for j,part in enumerate(("First","Second"))]
    return docs,qs,STEPS


def dataset():
    rng = random.Random(SEED+(171 if STRUCTURED else 170))
    texts = {}
    cases = []
    for make in (commands,temporal,procedural):
        for i in range(14 if STRUCTURED else 20):
            split = "train" if i<(6 if STRUCTURED else 8) else "test"
            docs,questions,labels = make(rng)
            anchors = [doc+"\n\n"+ANCHOR for doc in docs]
            for t in anchors:
                texts[t]=False
            for j,(question,a,b) in enumerate(questions):
                full = [p+"\n\n"+question for p in anchors]
                short = ANCHOR+"\n\n"+question
                for t in (*full,short):
                    texts[t]=True
                cases.append({"task":make.__name__,"split":split,"pair":i,"question_index":j,
                             "anchors":anchors,"full":full,"short":short,"targets":[a,b],"choices":labels})
    return texts,cases


def tokenizer_for(key):
    path = {"qwen7":"qwen7_mlx","qwen15":"qwen15","qwen":"qwen"}[key]
    return Tokenizer.from_file(str(WORK/path/"tokenizer.json"))


def encode(key,texts):
    tokenizer = tokenizer_for(key)
    prompts,positions,all_labels = [],[],None
    anchor_width = None
    for text,is_question in texts.items():
        item = tokenizer.encode(text,add_special_tokens=False)
        start = text.index(ANCHOR)
        end = start+len(ANCHOR)
        span = [i for i,(a,b) in enumerate(item.offsets) if a<end and b>start]
        assert span and (anchor_width is None or len(span)==anchor_width)
        anchor_width = len(span)
        positions.append([*span,len(item.ids)-1])
        prompts.append(item.ids)
        if is_question:
            options = [tokenizer.encode(text+" "+label,add_special_tokens=False).ids for label in LABELS]
            assert all(option[:-1]==item.ids for option in options),(key,text)
            ids = [option[-1] for option in options]
            assert len(set(ids))==len(ids) and (all_labels is None or all_labels==ids)
            all_labels = ids
    return tokenizer,prompts,positions,all_labels


def model_for(key):
    if key=="qwen7":
        return StreamedQuantizedQwen(WORK,8)
    if key=="qwen15":
        return QwenRecipient(WORK,12)
    return Model("qwen",WORK,"mps",12)


def score_model(key, prompts, positions, labels, *, layers=(), patch_layer=None, replacements=None):
    model = model_for(key)
    arguments = {"candidate_ids":labels}
    if layers:
        if key=="qwen7":
            arguments["capture_layers"]=layers
        elif key=="qwen15":
            arguments.update(capture_layer=layers,capture_only=False)
        else:
            arguments.update(capture=True,capture_layers=layers)
    if patch_layer is not None:
        arguments.update(patch_layer=patch_layer,replacements=replacements)
    _,tokens,extras = model.score(prompts,positions,[[labels[0]]]*len(prompts),**arguments)
    return tokens,extras


def capture(key,directory,data):
    tokenizer,prompts,positions,labels = data
    layers = LAYERS
    ordinary = []
    states = defaultdict(list)
    for start in range(0,len(prompts),72):
        sl=slice(start,start+72)
        tokens,extras=score_model(key,prompts[sl],positions[sl],labels,layers=layers)
        for layer in layers:
            states[layer].extend(extras[layer])
        ordinary.extend({"token_id":int(t),"greedy":tokenizer.decode([int(t)]),"logp":p.tolist()}
                        for t,p in zip(tokens,extras["candidate_log_probs"]))
        print(f"{key} captured {len(ordinary)}/{len(prompts)} prompts",flush=True)
    for layer,s in states.items():
        pack_spans(directory/f"{key}_{layer}.npz",s)
    (directory/f"{key}_ordinary.json").write_text(json.dumps(ordinary))


def fit(directory,source,recipient,index,cases):
    train = [c for c in cases if c["split"]=="train"]
    for layer in LAYERS:
        arrays = [np.asarray(read_spans(directory/f"{key}_{layer}.npz")) for key in (source,recipient)]
        if layer in ANSWER_LAYERS:
            ids = [index[t] for c in train for t in c["full"]]
            x,y = [a[:,-1:].astype("float64") for a in arrays]
        else:
            ids = list(dict.fromkeys(index[t] for c in train for t in c["anchors"]))
            x,y = [a[:,:-1].astype("float64") for a in arrays]
        ids = np.array(ids)
        mapper = alignment(x[ids].reshape(-1,x.shape[-1]),y[ids].reshape(-1,y.shape[-1]))
        mapped = mapper(x.reshape(-1,x.shape[-1])).reshape(*x.shape[:-1],y.shape[-1]).astype("float32")
        pack_spans(directory/f"{source}_{recipient}_{layer}.npz",mapped)
        print(f"Mapped block {layer+1} on {len(ids)} inputs",flush=True)
        if STRUCTURED and layer==27:
            full_ids=np.array([index[t] for c in cases for t in c["full"]])
            short_ids=np.array([index[c["short"]] for c in cases for _ in range(2)])
            residuals=[a[full_ids,0]-a[short_ids,0] for a in (x,y)]
            in_train=np.array([c["split"]=="train" for c in cases for _ in range(2)])
            residual_map=alignment(residuals[0][in_train],residuals[1][in_train])
            shifted=y[short_ids,0]+residual_map(residuals[0])
            pack_spans(directory/"residual_27.npz",shifted.astype("float32")[:,None,:])


def outputs_for(key,data,requests,layer):
    tokenizer,prompts,positions,labels=data
    results={}
    print(f"Recipient block {layer+1}: {len(requests)} patched inputs",flush=True)
    for start in range(0,len(requests),96):
        batch=requests[start:start+96]
        tokens,extras=score_model(key,[prompts[i] for _,i,_,_ in batch],
            [positions[i][site] for _,i,site,_ in batch],labels,patch_layer=layer,
            replacements=[values for _,_,_,values in batch])
        for (tag,_,_,_),t,p in zip(batch,tokens,extras["candidate_log_probs"]):
            results[tag]={"token_id":int(t),"greedy":tokenizer.decode([int(t)]),"logp":p.tolist()}
    return results


def outcome(p,choices):
    indices=[LABELS.index(k) for k in choices]
    return {**p,"candidate":LABELS[max(indices,key=lambda i:p["logp"][i])]}


def excerpt(c,arm):
    document = c["anchors"][arm].rsplit("\n\n",1)[0]
    if c["task"]=="commands":
        evidence = next(line for line in document.splitlines() if line.startswith(c["targets"][arm]+":"))
        if STRUCTURED:
            evidence += "\n\n" + document.split("Solved examples:\n",1)[1].split("\n\n",1)[0]
    elif c["task"]=="temporal":
        evidence = next(line for line in document.splitlines()
                        if f", {c['targets'][arm]} took office" in line)
        evidence = "Current bulletin for year 2040:\n" + evidence
    else:
        evidence = ("Examples:\n" + "\n\n".join(document.split("\n\n")[1:3]) if STRUCTURED
                    else "Examples:\n" + "\n".join(document.splitlines()[1:3]))
    return evidence + "\n\n" + c["short"]


def score_excerpts(key,directory,cases):
    checkpoint = directory/f"excerpt_{key}.json"
    if checkpoint.exists():
        return json.loads(checkpoint.read_text())
    texts = [excerpt(c,arm) for c in cases for arm in range(2)]
    tokenizer,prompts,spans,labels = encode(key,dict.fromkeys(texts,True))
    ids = {t:i for i,t in enumerate(dict.fromkeys(texts))}
    values = []
    for start in range(0,len(prompts),72):
        sl = slice(start,start+72)
        tokens,extra = score_model(key,prompts[sl],spans[sl],labels)
        values.extend({"token_id":int(t),"greedy":tokenizer.decode([int(t)]),
                       "logp":p.tolist()} for t,p in zip(tokens,extra["candidate_log_probs"]))
    result = [[{"prediction":values[ids[t]],"tokens":len(prompts[ids[t]]),"prompt":t}
               for t in texts[i:i+2]] for i in range(0,len(texts),2)]
    checkpoint.write_text(json.dumps(result))
    return result


def summary(records,sections):
    output={}
    for task in ("commands","temporal","procedural"):
        rows=[r for r in records if r["task"]==task]
        output[task]={}
        for method in sections:
            entry={}
            for metric in ("greedy","candidate"):
                answers=[[r["predictions"][method][arm][metric].strip().casefold() for arm in range(2)]
                         for r in rows]
                targets=[[label.casefold() for label in r["targets"]] for r in rows]
                hits=[a==b for a,b in zip(answers,targets)]
                by_pair=defaultdict(list)
                for h,r in zip(hits,rows):
                    by_pair[r["pair"]].append(h)
                entry[metric]={"both":sum(hits),"n":len(rows),
                               "individual":sum(a==b for xs,ys in zip(answers,targets)
                                                for a,b in zip(xs,ys)),
                               "both_questions":sum(all(h) for h in by_pair.values()),"pairs":len(by_pair)}
            output[task][method]=entry
    return output


def evaluate(directory,source,recipient,data,index,cases):
    _,prompts,_,_=data
    source_ordinary,recipient_ordinary = [
        json.loads((directory/f"{k}_ordinary.json").read_text()) for k in (source,recipient)]
    test=[c for c in cases if c["split"]=="test"]
    test_positions=[i for i,c in enumerate(cases) if c["split"]=="test"]
    excerpts = score_excerpts(recipient,directory,test)
    fitted={}
    for layer in LAYERS:
        mode = "full" if layer in ANSWER_LAYERS else "anchors"
        scope = slice(-1,None) if mode=="full" else slice(0,-1)
        values=read_spans(directory/f"{source}_{recipient}_{layer}.npz")
        requests=[((i,arm),index[c["short"]],scope,values[index[c[mode][arm]]])
                  for i,c in enumerate(test) for arm in range(2)]
        if layer==LAYERS[0]:
            native=read_spans(directory/f"{recipient}_{layer}.npz")
            requests += [((i,2),index[c["short"]],scope,native[index[c["short"]]][scope])
                         for i,c in enumerate(test)]
        if STRUCTURED and layer==27:
            residual=read_spans(directory/"residual_27.npz")
            requests += [((i,arm+3),index[c["short"]],scope,residual[2*row+arm])
                         for i,(row,c) in enumerate(zip(test_positions,test)) for arm in range(2)]
        checkpoint = directory/f"patch_{source}_{recipient}_{layer}.json"
        if checkpoint.exists():
            fitted[layer] = {tuple(map(int,k.split(":"))):p for k,p in json.loads(checkpoint.read_text()).items()}
        else:
            fitted[layer]=outputs_for(recipient,data,requests,layer)
            checkpoint.write_text(json.dumps({f"{i}:{arm}":p for (i,arm),p in fitted[layer].items()}))
    identity = 0
    records=[]
    for i,c in enumerate(test):
        short=index[c["short"]]
        identity += int(fitted[LAYERS[0]][i,2]["token_id"]==recipient_ordinary[short]["token_id"])
        predictions = {
            "short_unpatched":[recipient_ordinary[short]]*2,
            "recipient_full":[recipient_ordinary[index[t]] for t in c["full"]],
            "recipient_excerpt":[x["prediction"] for x in excerpts[i]],
            "donor_full":[source_ordinary[index[t]] for t in c["full"]],
        }
        for layer in LAYERS:
            name = f"{'conditioned_final' if layer in ANSWER_LAYERS else 'pre_question_prefix'}_block_{layer+1}"
            predictions[name] = [fitted[layer][i,arm] for arm in range(2)]
        if STRUCTURED:
            predictions["conditioned_residual_block_28"] = [fitted[27][i,arm+3] for arm in range(2)]
        records.append({**c,"excerpt":[x["prompt"] for x in excerpts[i]],
                        "recipient_tokens":{"short":len(prompts[short]),
                        "full":[len(prompts[index[t]]) for t in c["full"]],
                        "excerpt":[x["tokens"] for x in excerpts[i]]},
                        "predictions":{k:[outcome(p,c["choices"]) for p in raw] for k,raw in predictions.items()}})
    report = {"donor":source,"recipient":recipient,"identity_n":len(test),"identity_preserved":identity,
              "summary":summary(records,records[0]["predictions"]),"records":records}
    jointly_recalled = [r for r in records if all(
        [p["greedy"].strip().casefold() for p in r["predictions"][name]]
        ==[word.casefold() for word in r["targets"]] for name in ("donor_full","recipient_full"))]
    report["jointly_recalled"] = summary(jointly_recalled,records[0]["predictions"])
    OUTPUT.write_text(json.dumps(report,indent=2)+"\n")
    print({k:{n:v["greedy"] for n,v in p.items()} for k,p in report["summary"].items()},flush=True)
    print(f"Identity preserved {identity}/{len(test)}",flush=True)


def ordinary_calibration(key,directory,cases):
    rows = [c for c in cases if c["split"]=="train"]
    texts = dict.fromkeys((t for c in rows for t in c["full"]),True)
    tokenizer,prompts,positions,labels = encode(key,texts)
    tokens,state = score_model(key,prompts,positions,labels)
    predictions = {text:{"token_id":int(t),"greedy":tokenizer.decode([int(t)]),"logp":p.tolist()}
                   for text,t,p in zip(texts,tokens,state["candidate_log_probs"])}
    scored = [{**c,"predictions":{"donor":[outcome(predictions[t],c["choices"]) for t in c["full"]]}}
              for c in rows]
    result = summary(scored,["donor"])
    (directory/"pilot.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True)
    parser.add_argument("--checkpoint-dir",type=Path,required=True)
    args=parser.parse_args()
    directory=args.checkpoint_dir
    torch.set_num_threads(3)
    task,key=args.stage.split("_",1)
    source,recipient = ("qwen","qwen15") if key in ("small","qwen") else ("qwen15","qwen7")
    texts,cases=dataset()
    index={t:i for i,t in enumerate(texts)}
    if task=="fit":
        fit(directory,source,recipient,index,cases)
        return
    if key!="qwen7":
        torch.mps.set_per_process_memory_fraction(.15)
    if task=="pilot":
        ordinary_calibration(key,directory,cases)
        return
    data=encode(key if task=="capture" else recipient,texts)
    if task=="capture":
        capture(key,directory,data)
    else:
        evaluate(directory,source,recipient,data,index,cases)


if __name__=="__main__":
    main()
