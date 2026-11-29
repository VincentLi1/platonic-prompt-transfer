"""Run synthetic command-definition QA and activation transfer with the Qwen pair."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import random

import numpy as np
from tokenizers import Tokenizer
import torch

import reproduce_platos_key as bench
from reproduce_published_qwen_pair import QwenRecipient
from reproduce_subject_span_swap import pack_spans, read_spans
from stream_quantized_qwen import StreamedQuantizedQwen

WORK = Path("work")
OUT = Path("outputs")
OPS = ("read", "copy", "list", "search", "move", "create")
NAMES = {"unix": ("ls", "cat", "cp", "grep", "mv", "mkdir"),
         "nonce": ("dax", "wug", "zorb", "plim", "nuv", "drel")}
LAYERS = (5, 7, 10)
DONOR_BLOCK = 7
SEED = 211027


def dataset(directory):
    pilots = [json.loads((directory / f"smoke_{name}.json").read_text())
              for name in ("evaluate", "donor")]
    # Select using only the pilot, prioritizing the weakest model's recall.
    choice = max(sorted(pilots[0]), key=lambda k: (
        min(p[k]["constrained"] / p[k]["total"] for p in pilots),
        sum(p[k]["greedy"] / p[k]["total"] for p in pilots),
    ))
    count, template = choice.split(" ", 1)
    count = int(count)
    rng = random.Random(SEED)
    splits = ("train", "validation", "test")
    rows, cases = [], []
    for kind, names in NAMES.items():
        names = names[:count]
        # Disjoint main-run mappings across the three splits for each vocabulary.
        assignments = rng.sample(list(itertools.permutations(range(len(OPS)), count)), 26)
        for split, maps in zip(splits, (assignments[:14], assignments[14:18], assignments[18:])):
            environments = []
            for i, mapping in enumerate(maps):
                order = rng.sample(range(count), count)
                env = f"{kind}-{split}-{i}"
                entries = []
                for j, label in enumerate(mapping):
                    entry = {}
                    for neutral in (False, True) if split != "train" else (False,):
                        defs = "\n".join(f"{names[k]}: {'unknown' if neutral else OPS[mapping[k]]}" for k in order)
                        query = template.format(names[j])
                        start = len("Command meanings:\n" + defs + "\n\n") + template.index("{}")
                        entry[neutral] = len(rows)
                        rows.append(dict(split=split, regime=kind, environment=env, neutral=neutral,
                                         command=names[j], operation=label, start=start,
                                         prompt="Command meanings:\n"+defs+"\n\n"+query))
                    entries.append(entry)
                environments.append(entries)
            if split != "train":
                for i, env in enumerate(environments):
                    for j, entry in enumerate(env):
                        donor = entry[False]
                        target_label = rows[donor]["operation"]
                        nearby = [environments[(i+step) % len(environments)][j][False]
                                  for step in range(1, len(environments))]
                        other = next(m for m in nearby if rows[m]["operation"] != target_label)
                        cases.extend((dict(setting="conflict", donor=donor, recipient=other, split=split),
                                      dict(setting="neutral", donor=donor, recipient=entry[True], split=split)))
    return rows, cases, choice, pilots


def encode(rows, key):
    tokenizer = Tokenizer.from_file(str(WORK / key / "tokenizer.json"))
    prompts, spans, candidates = [], [], None
    for row in rows:
        p = row["prompt"]
        valid = tokenizer.encode(p, add_special_tokens=False)
        first = row["start"]
        stop = first + len(row["command"])
        assert p[first:stop] == row["command"]
        span = [i for i, (a, b) in enumerate(valid.offsets) if a < stop and b > first]
        options = [tokenizer.encode(p+" "+op, add_special_tokens=False).ids for op in OPS]
        if not all(option[:-1] == valid.ids for option in options):
            raise ValueError("Candidate labels must be single-token continuations")
        ids = [option[-1] for option in options]
        assert candidates is None or candidates == ids
        candidates = ids
        prompts.append(valid.ids)
        spans.append(span)
    return prompts, spans, candidates


def factual_maps(source_keys):
    original = json.loads((OUT / "results_published_qwen_pair.json").read_text())
    report = WORK / "qwen_pair_checkpoints"
    raw = bench.sample_facts(WORK / "counterfact.json", 450, original["seed"])
    with np.load(report / "recipient.npz", allow_pickle=False) as r:
        fact_index = {raw[i].case_id: j for j, i in enumerate(r["indices"])}
        ids = [fact_index[i] for i in original["fit_case_ids"]]
        y = r["layer_7"][ids].astype(np.float64)
    with np.load(report / "donor.npz", allow_pickle=False) as d:
        x = d["layer_7"][ids].astype(np.float64)
    final = bench.alignment(x, y)
    keys = [final(k[-1:]).astype(np.float32) for k in source_keys]
    del final, x, y
    full = json.loads((OUT / "results_subject_span_swap.json").read_text())
    n = full["training_subjects"]
    spans = WORK / "qwen_span_checkpoints"
    x = np.concatenate([k[:-1] for k in read_spans(spans / "donor_spans.npz")[:n]]).astype(np.float64)
    y = np.concatenate([k[:-1] for k in read_spans(spans / "recipient_spans.npz")[:n]]).astype(np.float64)
    earlier = bench.alignment(x, y)
    return [np.concatenate((earlier(k[:-1]).astype(np.float32), last)) if len(k)>1 else last
            for k, last in zip(source_keys, keys)]


def fit_maps(source, target, train):
    final = bench.alignment(np.stack([source[i][-1] for i in train]).astype("float64"),
                            np.stack([target[i][-1] for i in train]).astype("float64"))
    lasts = [final(x[-1:]).astype(np.float32) for x in source]
    del final
    chosen = [i for i in train if len(source[i]) > 1]
    earlier = bench.alignment(np.concatenate([source[i][:-1] for i in chosen]).astype("float64"),
                              np.concatenate([target[i][:-1] for i in chosen]).astype("float64"))
    return [np.concatenate((earlier(x[:-1]).astype(np.float32), last)) if len(x)>1 else last
            for x, last in zip(source, lasts)]


def load_qa(directory, key):
    return json.loads((directory / f"qa_{key}.json").read_text())


def score_sets(model, prompts, spans, ids, labels, cases, source_b, maps, rows, layers, config):
    def condition(j, name, layer, keys, use_full):
        return (j, name, layer, keys if use_full else keys[-1:], use_full)

    requested = defaultdict(list)
    for j, case in enumerate(cases):
        src, dst = case["donor"], case["recipient"]
        if config is None:
            for layer in layers:
                for name, keys in (("self_full", source_b[layer][src]), ("in_domain_full", maps[layer][src])):
                    requested[layer].append(condition(j, name, layer, keys, True))
            continue
        self_layer, cross_layer = config["self"], config["in_domain"]
        for name, layer, mapping in (("self", self_layer, source_b[self_layer]),
                                     ("in_domain", cross_layer, maps[cross_layer]),
                                     ("frozen", DONOR_BLOCK, maps["frozen"])):
            for full in (False, True):
                requested[layer].append(condition(j, name+("_full" if full else "_last"),
                                                  layer, mapping[src], full))
        requested[DONOR_BLOCK].append(condition(j, "identity", DONOR_BLOCK, source_b[DONOR_BLOCK][dst], True))
        shuffled = next(i for i, r in enumerate(rows) if r["split"] == rows[src]["split"]
                        and r["command"] == rows[src]["command"] and not r["neutral"]
                        and r["operation"] != rows[src]["operation"])
        requested[cross_layer].append(condition(j, "shuffled_full", cross_layer, maps[cross_layer][shuffled], True))

    for layer, queries in requested.items():
        print(f"Scoring {len(queries)} interventions at block {layer+1}", flush=True)
        # Bound retained streamed state on long prompts.
        for start in range(0, len(queries), 80):
            batch = queries[start:start+80]
            dest = [cases[j]["recipient"] for j, *_ in batch]
            target_labels = [labels[cases[j]["donor"]] for j, *_ in batch]
            _, first, extra = model.score(
                [prompts[i] for i in dest],
                [spans[i] if full else spans[i][-1:] for (_, _, _, _, full), i in zip(batch, dest)],
                [[ids[label]] for label in target_labels], patch_layer=layer,
                replacements=[keys for _, _, _, keys, _ in batch], candidate_ids=ids,
            )
            for (j, name, _, _, _), i, label, greedy, logits in zip(
                batch, dest, target_labels, first, extra["candidate_log_probs"]
            ):
                prediction = int(logits.argmax())
                p = cases[j].setdefault("conditions", {})
                key = name if config is not None else f"{name}_{layer}"
                p[key] = dict(candidate=OPS[prediction], correct=prediction==label,
                              greedy=model.tokenizer.decode([int(greedy)]), greedy_correct=int(greedy)==ids[label],
                              donor_log_probability=float(logits[label]),
                              donor_log_odds_vs_recipient=float(logits[label]-logits[labels[i]])
                              if cases[j]["setting"]=="conflict" else None)


def grouped_rates(cases):
    out = {}
    for k in cases[0]["conditions"]:
        values = [r["conditions"][k] for r in cases]
        out[k] = {
            "n":len(values), "constrained":sum(x["correct"] for x in values),
            "greedy":sum(x["greedy_correct"] for x in values),
            "mean_donor_log_probability":float(np.mean([x["donor_log_probability"] for x in values])),
        }
        odds = [v["donor_log_odds_vs_recipient"] for v in values if v["donor_log_odds_vs_recipient"] is not None]
        if odds:
            out[k]["mean_donor_log_odds_vs_recipient"] = float(np.mean(odds))
    return out


def summary(cases):
    out = {"all":grouped_rates(cases)}
    for field in ("setting","regime","token_count","donor_operation"):
        out[field] = {}
        for k in sorted({r[field] for r in cases}):
            selected = [r for r in cases if r[field]==k]
            out[field][str(k)] = {"all":grouped_rates(selected)}
            eligible = [r for r in selected if r["recalled"]]
            if eligible:
                out[field][str(k)]["joint_recall"] = grouped_rates(eligible)
    elig = [r for r in cases if r["recalled"]]
    if elig:
        out["joint_recall"] = grouped_rates(elig)
    out["paired_gain"] = {}
    for setting in ("conflict", "neutral"):
        selected = [r for r in cases if r["setting"] == setting and r["recalled"]]
        if not selected:
            continue
        by_env = defaultdict(list)
        for r in selected:
            by_env[r["donor_environment"]].append(r)
        rng = np.random.default_rng(SEED)
        cluster_ids = rng.integers(0, len(by_env), size=(5000, len(by_env)))
        counts = np.array([len(v) for v in by_env.values()])
        estimates = {}
        for first, second in (("self_full", "self_last"), ("in_domain_full", "in_domain_last"),
                              ("in_domain_full", "unpatched"), ("frozen_full", "unpatched")):
            gains = np.array([sum(int(r["conditions"][first]["correct"]) -
                                  int(r["conditions"][second]["correct"]) for r in cluster)
                              for cluster in by_env.values()])
            samples = gains[cluster_ids].sum(axis=1) / counts[cluster_ids].sum(axis=1)
            estimates[f"{first}_minus_{second}"] = {
                "delta": float(gains.sum() / counts.sum()),
                "bootstrap_ci_95": np.quantile(samples, (0.025, 0.975)).tolist(),
                "donor_environment_clusters": len(by_env),
            }
        out["paired_gain"][setting] = estimates
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("select", "donor", "fit", "controls", "evaluate"))
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.checkpoint_dir
    rows, cases, choice, pilots = dataset(directory)
    if args.stage == "select":
        print(f"Pilot-selected prompt: {choice}; {len(rows)} command prompts", flush=True)
    ap, aspans, aid = encode(rows, "qwen7_mlx")
    bp, bspans, bid = encode(rows, "qwen15")
    if any(len(a)!=len(b) for a,b in zip(aspans,bspans)):
        raise ValueError("The models must tokenize command spans to equal lengths")
    labels = [r["operation"] for r in rows]
    torch.set_num_threads(3)
    if args.stage in ("select", "evaluate"):
        torch.mps.set_per_process_memory_fraction(.15)
    if args.stage in ("select", "donor"):
        is_donor = args.stage == "donor"
        # Split the QA/capture inputs in bounded chunks; the streamed donor
        # loads a fresh set of native layers for each chunk.
        keep = [i for i,r in enumerate(rows) if not (is_donor and r["neutral"])]
        collected = defaultdict(list)
        scores = {}
        for start in range(0, len(keep), 120):
            chunk = keep[start:start+120]
            if is_donor:
                model = StreamedQuantizedQwen(WORK, 16)
                p, s, ids = ap, aspans, aid
                kw = {"capture_layers":(DONOR_BLOCK,)}
            else:
                model = QwenRecipient(WORK, 16)
                p, s, ids = bp, bspans, bid
                kw = {"capture_layer":LAYERS,"capture_only":False}
            _, first, result = model.score(
                [p[i] for i in chunk], [s[i] for i in chunk], [[ids[labels[i]]] for i in chunk],
                candidate_ids=ids, **kw,
            )
            for i, token, logp in zip(chunk, first, result.pop("candidate_log_probs")):
                scores[i] = {"prediction":int(logp.argmax()), "first_token":int(token),
                             "greedy":model.tokenizer.decode([int(token)]), "log_probs":logp.tolist(),
                             "correct":int(logp.argmax())==labels[i], "greedy_correct":int(token)==ids[labels[i]]}
            for layer, states in result.items():
                collected[layer].extend(states)
            del model
        key = "qwen7" if is_donor else "qwen15"
        (directory / f"qa_{key}.json").write_text(json.dumps(scores))
        if is_donor:
            (directory / "donor_indices.json").write_text(json.dumps(keep))
        for layer, states in collected.items():
            pack_spans(directory / f"{key}_{layer}.npz", states)
        print(key, sum(v["correct"] for i,v in scores.items() if not rows[i]["neutral"]),
              sum(not rows[i]["neutral"] for i in scores), "constrained QA", flush=True)
        return

    qa15, qa7 = (load_qa(directory, k) for k in ("qwen15","qwen7"))
    # Every intervened donor prompt is informed.
    train = [i for i,r in enumerate(rows) if r["split"]=="train" and qa15[str(i)]["correct"] and qa7[str(i)]["correct"]]
    source_b = {layer:read_spans(directory / f"qwen15_{layer}.npz") for layer in LAYERS}
    if args.stage in ("fit","controls"):
        keep = json.loads((directory / "donor_indices.json").read_text())
        keys = read_spans(directory / f"qwen7_{DONOR_BLOCK}.npz")
        available = dict(zip(keep,keys))
        source_a = [available[i] if i in available else np.zeros((len(aspans[i]),keys[0].shape[1]),np.float32)
                    for i in range(len(rows))]
        if args.stage=="controls":
            pack_spans(directory / "frozen.npz", factual_maps(source_a))
        else:
            print(f"Fit uses {len(train)} jointly recalled training prompts", flush=True)
            if len(train)<12: raise RuntimeError("Too few jointly understood training prompts")
            for layer in LAYERS:
                pack_spans(directory / f"in_domain_{layer}.npz", fit_maps(source_a,source_b[layer],train))
        return

    model = QwenRecipient(WORK,16)
    maps = {layer:read_spans(directory / f"in_domain_{layer}.npz") for layer in LAYERS}
    maps["frozen"] = read_spans(directory / "frozen.npz")
    for case in cases:
        src,dst = case["donor"],case["recipient"]
        a,b = qa7[str(src)],qa15[str(dst)]
        case.update(regime=rows[src]["regime"], token_count=len(bspans[dst]), donor_operation=OPS[labels[src]],
                    donor_environment=rows[src]["environment"], donor_prompt=rows[src]["prompt"],
                    recipient_prompt=rows[dst]["prompt"], command=rows[src]["command"],
                    recipient_defined_operation=OPS[labels[dst]] if case["setting"]=="conflict" else None,
                    recalled=a["correct"] and qa15[str(src)]["correct"] and
                    (case["setting"]=="neutral" or b["correct"]),
                    donor_understood=a["correct"], recipient_donor_understood=qa15[str(src)]["correct"])
    val = [c for c in cases if c["split"]=="validation"]
    test = [c for c in cases if c["split"]=="test"]
    score_sets(model,bp,bspans,bid,labels,val,source_b,maps,rows,LAYERS,None)
    eligible = [c for c in val if c["recalled"]] or val
    config = {k:max(LAYERS,key=lambda l:sum(c["conditions"][f"{k}_full_{l}"]["correct"] for c in eligible))
              for k in ("self","in_domain")}
    print(f"Validation selected {config}",flush=True)
    score_sets(model,bp,bspans,bid,labels,test,source_b,maps,rows,LAYERS,config)
    for c in test:
        i,src = c["recipient"], c["donor"]
        base = qa15[str(i)]
        logp = base["log_probs"]
        label = labels[src]
        c["conditions"]["unpatched"] = {
            "candidate":OPS[base["prediction"]], "correct":base["prediction"]==label,
            "greedy":base["greedy"], "greedy_correct":base["first_token"]==bid[label],
            "donor_log_probability":logp[label], "donor_log_odds_vs_recipient":logp[label]-logp[labels[i]]
            if c["setting"]=="conflict" else None,
        }
        c["identity_preserved_candidate"] = c["conditions"]["identity"]["candidate"]==OPS[base["prediction"]]
        c["identity_preserved_greedy"] = c["conditions"]["identity"]["greedy"]==base["greedy"]
        c["neutral_length_matched"] = c["setting"]!="neutral" or len(bp[i])==len(bp[src])
    result = dict(seed=SEED, prompt_choice=choice, pilot=pilots, operations=OPS,
                  donor_block_zero_indexed=DONOR_BLOCK, selected_recipient_blocks_zero_indexed=config,
                  training_joint_qa=len(train), qa_by_model={},
                  validation=grouped_rates(eligible), validation_records=val,
                  test_summary=summary(test), test_records=test, dataset=rows)
    for key,qa in (("qwen15",qa15),("qwen7",qa7)):
        result["qa_by_model"][key]={}
        for split,kind in itertools.product(("train","validation","test"),NAMES):
            vals=[qa[str(i)] for i,r in enumerate(rows) if r["split"]==split and r["regime"]==kind and not r["neutral"]]
            result["qa_by_model"][key][f"{split}_{kind}"]={
                "n":len(vals),"constrained":sum(r["correct"] for r in vals),"greedy":sum(r["greedy_correct"] for r in vals),
            }
    (OUT/"results_command_semantics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["test_summary"]["all"],flush=True)


if __name__=="__main__":
    main()
