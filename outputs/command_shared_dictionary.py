"""Test command-name keys with shared, conflicting, and missing bindings."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import random

import numpy as np
from tokenizers import Tokenizer
import torch

from command_semantics import NAMES, OPS, OUT, SEED, WORK
from reproduce_platos_key import Model, alignment
from reproduce_published_qwen_pair import QwenRecipient
from reproduce_subject_span_swap import pack_spans, read_spans
from stream_quantized_qwen import StreamedQuantizedQwen
from stream_recent_models import StreamedRecentModel

LAYERS = {"qwen7_mlx": (7, 13), "qwen15": (7, 13), "morena": (7, 13), "lfm": (4, 8),
          "qwen": (6, 11), "smol": (5, 9)}
LATE = 22
SITES = {"name":0, "final":1}
DIRECTIONS = (("qwen7_mlx","qwen15"), ("morena","lfm"), ("lfm","morena"),
              ("qwen","smol"), ("smol","qwen"))
CONTEXTS = ("shared","conflict","unknown")
OUTPUT = OUT/"results_command_shared_dictionary.json"


def prompt(dictionary, order, command):
    lines = "\n".join(f"{name}: {dictionary[name]}" for name in order)
    return ("Custom command meanings for this puzzle:\n"+lines+
            "\nreck: inspect\n\nreck performs the operation: inspect\n\n"+
            command+" performs the operation:")


def dataset():
    rng = random.Random(SEED+103)
    texts = {}
    cases = []
    train = []

    def add(dictionary,order,name):
        text = prompt(dictionary,order,name)
        texts[text] = name
        return text

    for regime,names in NAMES.items():
        assignments = rng.sample(list(itertools.permutations(OPS)),18)
        for idx,values in enumerate(assignments):
            dictionary = dict(zip(names,values))
            order = rng.sample(names,len(names))
            if idx < 9:
                train.extend(add(dictionary,order,name) for name in names)
                continue
            split = "validation" if idx < 12 else "test"
            four = rng.sample(names,4)
            pairs = [(four[0],four[1]),(four[1],four[0]),(four[2],four[3]),(four[3],four[2])]
            for src,dst in pairs:
                a,b = dictionary[src],dictionary[dst]
                changed = rng.choice([x for x in OPS if x not in (a,b)])
                maps = {"shared":dictionary,"conflict":{**dictionary,src:changed},
                        "unknown":{**dictionary,src:"unknown"}}
                contexts = {mode:{"prompt":add(m,order,dst),"literal":add(m,order,src)} for mode,m in maps.items()}
                cases.append({"split":split,"regime":regime,"environment":f"{regime}-{idx}",
                              "source_name":src,"recipient_name":dst,"source_operation":a,
                              "recipient_operation":b,"changed_operation":changed,"contexts":contexts})
    assert len(set(train)) == len(train)
    return list(texts), texts, train, cases


def encode(key, texts, names):
    tokenizer = Tokenizer.from_file(str(WORK/key/"tokenizer.json"))
    prefix = [tokenizer.token_to_id("<eos>")] if key=="morena" else []
    prompts, spans, labels = [], [], None
    for text in texts:
        name = names[text]
        raw = tokenizer.encode(text,add_special_tokens=False)
        start = text.rindex("\n")+1
        overlap = [i+len(prefix) for i,(a,b) in enumerate(raw.offsets) if a<start+len(name) and b>start]
        assert overlap and text[start:].startswith(name+" ")
        prompts.append(prefix+raw.ids)
        spans.append([overlap[-1], len(prompts[-1])-1])
        continuations = [tokenizer.encode(text+" "+op,add_special_tokens=False).ids for op in OPS]
        assert all(x[:-1]==raw.ids for x in continuations),(key,text,continuations)
        ids = [x[-1] for x in continuations]
        assert labels is None or ids==labels
        labels = ids
    return tokenizer,prompts,spans,labels


def load_model(key):
    if key=="qwen7_mlx":
        return StreamedQuantizedQwen(WORK,16)
    if key=="qwen15":
        return QwenRecipient(WORK,16)
    if key in ("qwen","smol"):
        return Model(key,WORK,"mps",16)
    return StreamedRecentModel(key,WORK,16)


def ordinary_prediction(tokenizer, token, logp):
    return {"greedy":tokenizer.decode([int(token)]),"token_id":int(token),
            "candidate":OPS[logp.argmax()]}


def capture(key, data, directory):
    tokenizer,prompts,spans,labels = data
    captures = defaultdict(list)
    ordinary = []
    layers = (*LAYERS[key],LATE)
    for start in range(0,len(prompts),140):
        stop = start+140
        model = load_model(key)
        arg = "capture_layers" if key=="qwen7_mlx" else "capture_layer"
        capture_options = {arg:layers,"capture_only":False}
        if key in ("qwen","smol"):
            capture_options = {"capture":True,"capture_layers":layers}
        _,tokens,extras = model.score(prompts[start:stop],spans[start:stop],
            [[labels[0]]]*len(prompts[start:stop]),candidate_ids=labels,
            **capture_options)
        for layer in layers:
            captures[layer].extend(extras[layer])
        ordinary.extend(ordinary_prediction(tokenizer,t,p) for t,p in zip(tokens,extras["candidate_log_probs"]))
        del model
    for layer,values in captures.items():
        pack_spans(directory/f"{key}_{layer}.npz",values)
    (directory/f"{key}_ordinary.json").write_text(json.dumps(ordinary))


def map_path(directory,donor,recipient,a,b):
    return directory/f"{donor}_{recipient}_{a}_{b}.npz"


def fit_maps(directory, indices):
    for donor,recipient in DIRECTIONS:
        if not all((directory/f"{key}_ordinary.json").exists() for key in (donor,recipient)):
            continue
        combinations = [(*pair,"name") for pair in itertools.product(LAYERS[donor], LAYERS[recipient])]
        combinations.append((LATE,LATE,"final"))
        for a,b,site in combinations:
            path = map_path(directory,donor,recipient,a,b)
            if path.exists():
                continue
            k = SITES[site]
            x,y = [np.asarray(read_spans(directory/f"{key}_{layer}.npz"))[:,k]
                   for key,layer in ((donor,a),(recipient,b))]
            mapper = alignment(x[indices].astype("float64"),y[indices].astype("float64"))
            pack_spans(path,mapper(x).astype("float32")[:,None,:])
        print(f"Fitted independent layer grid for {donor} → {recipient}",flush=True)


def evaluate(model,data,requests,layer):
    tokenizer,prompts,spans,labels = data
    predicted = {}
    print(f"Block {layer+1}: {len(requests)} swaps",flush=True)
    for offset in range(0,len(requests),96):
        batch = requests[offset:offset+96]
        _,tokens,extra = model.score(
            [prompts[i] for _,i,_,_ in batch],[[spans[i][site]] for _,i,site,_ in batch],
            [[labels[0]]]*len(batch),candidate_ids=labels,patch_layer=layer,
            replacements=[v for _,_,_,v in batch])
        predicted.update({tag:ordinary_prediction(tokenizer,t,p)
                          for (tag,_,_,_),t,p in zip(batch,tokens,extra["candidate_log_probs"])})
    return predicted


def matches(p,label,metric="greedy"):
    return p[metric].strip().lower()==label


def sources(cases,index):
    return [index[c["contexts"]["shared"]["literal"]] for c in cases]


def understood(c,index,ordinary_donor,ordinary_recipient,metric="greedy"):
    pair = c["contexts"]["shared"]
    return all(matches(ordinary[index[pair[role]]],c[label],metric)
               for ordinary in (ordinary_donor,ordinary_recipient)
               for role,label in (("prompt","recipient_operation"),("literal","source_operation")))


def outcome(cases,index,ordinary_donor,ordinary_recipient,predictions):
    groups = {
        "all":list(range(len(cases))),
        "jointly_recalled":[i for i,c in enumerate(cases) if understood(c,index,ordinary_donor,ordinary_recipient)],
    }
    for name in NAMES:
        groups[name] = [i for i,c in enumerate(cases) if c["regime"]==name]
    # In this subset, the recipient also demonstrates ordinary recall of the
    # counterfactual binding when asked about the donor name verbatim.
    groups["jointly_recalled_and_conflict_literal"] = [
        i for i in groups["jointly_recalled"] if matches(
            ordinary_recipient[index[cases[i]["contexts"]["conflict"]["literal"]]],
            cases[i]["changed_operation"])]
    output = {}
    for group,indices in groups.items():
        methods = {}
        for method in ("unpatched","literal","identity","self_name","cross_name","cross_final"):
            by_context={}
            for context in CONTEXTS:
                def record(i):
                    if method in ("unpatched","literal"):
                        return ordinary_recipient[index[cases[i]["contexts"][context][
                            "literal" if method=="literal" else "prompt"]]]
                    return predictions[f"{i}:{context}:{method}"]
                pairs = [(cases[i],record(i)) for i in indices]
                counts={"n":len(pairs)}
                for metric in ("greedy","candidate"):
                    counts[metric] = {
                        "donor":sum(matches(p,c["source_operation"],metric) for c,p in pairs),
                        "changed":sum(matches(p,c["changed_operation"],metric) for c,p in pairs),
                        "recipient":sum(matches(p,c["recipient_operation"],metric) for c,p in pairs),
                    }
                if method not in ("unpatched","literal"):
                    counts["literal_token_agreement"]=sum(
                        p["token_id"]==ordinary_recipient[index[c["contexts"][context]["literal"]]]["token_id"]
                        for c,p in pairs)
                by_context[context]=counts
            by_context["paired_greedy"]={
                "follows_shared_then_conflict":sum(
                    matches(predictions[f"{i}:shared:{method}"],cases[i]["source_operation"]) and
                    matches(predictions[f"{i}:conflict:{method}"],cases[i]["changed_operation"])
                    for i in indices),
                "donor_in_both":sum(all(matches(predictions[f"{i}:{mode}:{method}"],cases[i]["source_operation"])
                                        for mode in ("shared","conflict")) for i in indices),
            } if method not in ("unpatched","literal") else {}
            methods[method]=by_context
        output[group]=methods
    return output


def score_direction(directory,recipient,data,index,cases):
    donor = next(a for a,b in DIRECTIONS if b==recipient)
    ordinary = {key:json.loads((directory/f"{key}_ordinary.json").read_text()) for key in (donor,recipient)}
    validation = [c for c in cases if c["split"]=="validation"]
    test = [c for c in cases if c["split"]=="test"]
    model = load_model(recipient)
    val_ids = [i for i,c in enumerate(validation) if understood(c,index,ordinary[donor],ordinary[recipient])]
    ranking_ids = val_ids or list(range(len(validation)))
    validation_scores = {}
    for b in LAYERS[recipient]:
        requests=[]
        for a in LAYERS[donor]:
            mapped = read_spans(map_path(directory,donor,recipient,a,b))
            requests.extend((f"{a}:{i}",index[c["contexts"]["shared"]["prompt"]],SITES["name"],mapped[src])
                            for i,(c,src) in enumerate(zip(validation,sources(validation,index))))
        predictions=evaluate(model,data,requests,b)
        for a in LAYERS[donor]:
            validation_scores[(a,b)] = sum(matches(predictions[f"{a}:{i}"],validation[i]["source_operation"])
                                                for i in ranking_ids)
    a,b = max(validation_scores,key=validation_scores.get)
    print(f"{donor} → {recipient}: {len(val_ids)}/{len(validation)} jointly recalled validation pairs; "
          f"chose blocks {a+1} → {b+1}",flush=True)
    native = read_spans(directory/f"{recipient}_{b}.npz")
    mapped = read_spans(map_path(directory,donor,recipient,a,b))
    late = read_spans(map_path(directory,donor,recipient,LATE,LATE))
    early_requests,late_requests = [],[]
    for i,(c,src) in enumerate(zip(test,sources(test,index))):
        for context in CONTEXTS:
            dst=index[c["contexts"][context]["prompt"]]
            for method,replacement in (("identity",native[dst][0:1]),("self_name",native[src][0:1]),
                                       ("cross_name",mapped[src])):
                early_requests.append((f"{i}:{context}:{method}",dst,SITES["name"],replacement))
            late_requests.append((f"{i}:{context}:cross_final",dst,SITES["final"],late[src]))
    predictions = evaluate(model,data,early_requests,b)
    predictions.update(evaluate(model,data,late_requests,LATE))
    identity = sum(all(predictions[f"{i}:{mode}:identity"][field]==
                       ordinary[recipient][index[c["contexts"][mode]["prompt"]]][field]
                       for field in ("token_id","candidate"))
                   for i,c in enumerate(test) for mode in CONTEXTS)
    result={"donor":donor,"recipient":recipient,"chosen_blocks":[a+1,b+1],
            "validation_jointly_recalled":len(val_ids),"validation_n":len(ranking_ids),
            "validation":[{"blocks":[a+1,b+1],"correct":n} for (a,b),n in validation_scores.items()],
            "identity_preserved":identity,"identity_n":len(test)*len(CONTEXTS),
            "summary":outcome(test,index,ordinary[donor],ordinary[recipient],predictions),
            "records":[{**c,"ordinary_donor":ordinary[donor][src],
                        "ordinary_donor_recipient_query":ordinary[donor][index[c["contexts"]["shared"]["prompt"]]],
                        "predictions":{mode:{
                            "unpatched":ordinary[recipient][index[c["contexts"][mode]["prompt"]]],
                            "literal":ordinary[recipient][index[c["contexts"][mode]["literal"]]],
                            **{method:predictions[f"{i}:{mode}:{method}"]
                               for method in ("identity","self_name","cross_name","cross_final")}}
                                       for mode in CONTEXTS}}
                       for i,(c,src) in enumerate(zip(test,sources(test,index)))]}
    (directory/f"results_{recipient}.json").write_text(json.dumps(result,indent=2)+"\n")
    print({g:{k:r[k]["greedy"] for k in CONTEXTS}
           for g,entry in result["summary"].items() for r in [entry["cross_name"]]},flush=True)
    saved = [directory/f"results_{b}.json" for _,b in DIRECTIONS]
    if all(p.exists() for p in saved):
        OUTPUT.write_text(json.dumps({"directions":[json.loads(p.read_text()) for p in saved]},indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True)
    parser.add_argument("--checkpoint-dir",type=Path,required=True)
    args=parser.parse_args()
    directory=args.checkpoint_dir
    torch.set_num_threads(3)
    texts,names,train,cases=dataset()
    index={t:i for i,t in enumerate(texts)}
    if args.stage=="fit":
        fit_maps(directory,[index[t] for t in train])
        return
    torch.mps.set_per_process_memory_fraction(.15)
    task,key=args.stage.split("_",1)
    data=encode(key,texts,names)
    if task=="capture":
        capture(key,data,directory)
        ordinary=json.loads((directory/f"{key}_ordinary.json").read_text())
        shared=[c for c in cases if c["split"]=="test"]
        print(f"{key}: shared dictionary ordinary recall "
              f"{sum(matches(ordinary[index[c['contexts']['shared'][role]]],c[target]) for c in shared for role,target in [('prompt','recipient_operation'),('literal','source_operation')])}/{2*len(shared)}",
              flush=True)
    else:
        score_direction(directory,key,data,index,cases)


if __name__=="__main__":
    main()
