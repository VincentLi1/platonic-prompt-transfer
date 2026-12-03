"""Query-conditioned activation transfer from retrieved prose to a text-only question."""
import argparse
import json
from pathlib import Path
import random

import mlx.core as mx
import numpy as np

from codebase_jcomm import CUE, LETTERS, blocks, softmax, tokens, unit
from codebase_latent_transfer import Worker
from codebase_transfer_diagnostics import QWEN, projected

ROOT = Path("work/retrieved_text_calibration")
LABELS = (
    ("Maple", "Birch", "Cedar", "Willow", "Oak", "Pine"),
    ("Amber", "Silver", "Pearl", "Copper", "Gold", "Jade"),
    ("North", "South", "East", "West", "Central", "Upper"),
    ("Mercury", "Venus", "Mars", "Saturn", "Jupiter", "Neptune"),
)
EVENTS = ("Starling", "Granite", "Mosaic", "Harbor")
GENERIC = ("red", "blue", "green", "orange", "purple", "yellow")
CONDITIONS = ("generic", "query_only", "keywords_only", "query_and_keywords")
INSTRUCTION = "Use the evidence to answer the question. Reply with the letter of the correct option."


def question(i):
    return f"Which room currently contains the {EVENTS[i]} exhibit?"


def data():
    rng = random.Random(303031)
    rows = []
    for pair, names in enumerate(LABELS):
        a, b, old, extra = rng.sample(names, 4)
        for arm, value in enumerate((a, b)):
            passage = (f"The first draft listed the {EVENTS[pair]} exhibit in Room {old}. "
                       f"That plan was canceled after a floor repair. A rehearsal still uses Room {old}.\n\n"
                       f"The facilities log confirms that volunteers moved the {EVENTS[pair]} exhibit to Room {value}. "
                       f"The exhibit remains there today. The log mentions Room {extra} only as the staff break room.")
            rows.append({"pair": pair, "arm": arm, "answer": value, "passage": passage,
                         "question": question(pair), "options": names})
    return rows


def calibration(pair, condition):
    use_query = condition in ("query_only", "query_and_keywords")
    use_keywords = condition in ("keywords_only", "query_and_keywords")
    labels = LABELS[pair] if use_keywords else GENERIC
    q = question(pair) if use_query else "Which compartment currently contains the delivery?"
    rows = []
    for i, word in enumerate(labels):
        distractor = labels[(i+2) % len(labels)]
        if use_query:
            passage = (f"A floor directory was revised this afternoon. The current location of the {EVENTS[pair]} "
                       f"exhibit is Room {word}. Room {distractor} contains the unrelated lantern exhibit.")
        else:
            passage = (f"The loading manifest has an update. The delivery is now inside compartment {word}. "
                       f"The other shipment occupies compartment {distractor}.")
        # Each candidate label is the answer once in calibration. Randomizing
        # the option order per synthetic example avoids a fixed letter shortcut.
        option_order = list(labels)
        random.Random(4923 + i).shuffle(option_order)
        rows.append((q, passage, option_order))
    return rows


def encode(worker, q, options, passage="", *, hint=False):
    evidence = f"Retrieved passage:\n{passage}\n\n" if passage else ""
    menu = "\n".join(f"{letter}. {item}" for letter, item in zip(LETTERS, options))
    instruction = INSTRUCTION + (" A sender hint follows before the final answer." if hint else "")
    text = worker.t.apply_chat_template(
        [{"role":"user", "content":f"{instruction}\n\n{evidence}Question: {q}\n\n{menu}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = worker.t.encode(text, add_special_tokens=False)
    for letter, token in zip(LETTERS, tokens(worker, LETTERS)):
        assert worker.t.encode(text + letter, add_special_tokens=False) == ids + [token]
    return ids


def evidence_state(worker, q, options, passage):
    base = encode(worker, q, options)
    base_h, base_logits = blocks(worker, base)
    evidence_h, evidence_logits = blocks(worker, encode(worker, q, options, passage))
    return evidence_h - base_h, evidence_logits, base, base_h, base_logits


def source(root):
    worker = Worker(QWEN, "0.8B")
    ids = tokens(worker, LETTERS)
    anchors = {}
    for pair in range(len(LABELS)):
        for condition in CONDITIONS:
            anchors[f"{pair}_{condition}"] = anchors["0_generic"] if pair and condition == "generic" else np.stack([
                evidence_state(worker, q, options, passage)[0] for q, passage, options in calibration(pair, condition)
            ])
        print(f"Sender calibration for passage topic {pair+1}/{len(LABELS)}", flush=True)
    records = []
    for case in data():
        order = list(case["options"])
        random.Random(8340 + case["pair"]).shuffle(order)
        for index, options in enumerate((order, order[::-1])):
            delta, logits, _, _, _ = evidence_state(worker, case["question"], options, case["passage"])
            records.append({**case, "options": options, "order_index": index, "delta": delta.tolist(),
                            "scores": softmax(logits[ids]).tolist()})
    np.savez(root / "source_calibration.npz", **anchors)
    (root / "source.json").write_text(json.dumps(records, indent=2) + "\n")


def target(root):
    worker = Worker(QWEN, "2B")
    ids = tokens(worker, LETTERS)
    records = json.loads((root / "source.json").read_text())
    with np.load(root / "source_calibration.npz") as archive:
        anchors = dict(archive)
    controls = {(x["pair"], x["arm"], x["order_index"]): x for x in records}
    results = []
    generic_target = None
    for pair in range(len(LABELS)):
        subset = [r for r in records if r["pair"] == pair]
        source = np.asarray([r["delta"] for r in subset])
        swapped = np.asarray([controls[pair, r["arm"] ^ 1, r["order_index"]]["delta"] for r in subset])
        maps = {}
        for condition in CONDITIONS:
            if condition == "generic" and generic_target is not None:
                calibration_t = generic_target
            else:
                calibration_t = np.stack([
                    evidence_state(worker, q, options, passage)[0]
                    for q, passage, options in calibration(pair, condition)
                ])
                if condition == "generic":
                    generic_target = calibration_t
            a = anchors[f"{pair}_{condition}"]
            maps[condition] = projected(a[None], calibration_t[None], source[None])[0]
            if condition == "query_and_keywords":
                maps["opposite_passage"] = projected(a[None], calibration_t[None], swapped[None])[0]
                maps["shuffled_map"] = projected(a[None], calibration_t[None], source[None], shuffled=True)[0]
        for i, row in enumerate(subset):
            options = row["options"]
            _, texts, question_ids, h, blank = evidence_state(worker, row["question"], options, row["passage"])
            def summarize(probs):
                return {"choice": options[int(np.argmax(probs))], "probs": np.asarray(probs).tolist()}
            scores = {"blank": summarize(softmax(blank[ids])), "full_passage": summarize(softmax(texts[ids])),
                      "donor_direct": summarize(row["scores"])}
            for name, shifts in maps.items():
                _, output = blocks(worker, question_ids, write=h + shifts[i], position=len(question_ids)-1)
                scores[name] = summarize(softmax(output[ids]))
            results.append({key:value for key,value in row.items() if key not in ("delta","scores")} | {
                "conditions": scores})
        print(f"Scored passage topic {pair+1}/{len(LABELS)}", flush=True)
    Path("outputs/results_retrieved_text_calibration.json").write_text(json.dumps({
        "cases":results, "calibration_examples_per_map": 6, "calibration_conditions": CONDITIONS,
    }, indent=2) + "\n")


def diagnose(root):
    worker = Worker(QWEN, "2B")
    letter_ids = tokens(worker, LETTERS)
    embeddings = np.asarray(worker.dec.embed_tokens(mx.array(letter_ids)).astype(mx.float32))
    radius = np.mean(np.linalg.norm(embeddings, axis=-1))
    neutral = tokens(worker, ["?"])[0]
    cue = worker.t.encode(CUE, add_special_tokens=False)
    records = json.loads((root / "source.json").read_text())
    lookup = {(r["pair"], r["arm"], r["order_index"]): r for r in records}
    with np.load(root / "source_calibration.npz") as archive:
        anchors = dict(archive)
    output = []
    generic_target = None
    for pair in range(len(LABELS)):
        subset = [r for r in records if r["pair"] == pair]
        held = np.asarray([r["delta"] for r in subset])
        mapped = {}
        for condition in ("generic", "query_and_keywords"):
            if condition == "generic" and generic_target is not None:
                native = generic_target
            else:
                native = np.stack([
                    evidence_state(worker, q, options, passage)[0]
                    for q, passage, options in calibration(pair, condition)
                ])
                if condition == "generic":
                    generic_target = native
            states = projected(anchors[f"{pair}_{condition}"][None], native[None], held[None])[0]
            mapped[condition] = states
            mapped[f"{condition}_normalized"] = unit(states) * np.median(np.linalg.norm(native, axis=-1))
        for i, row in enumerate(subset):
            q, options = row["question"], row["options"]
            native_delta, full, ids, h, blank = evidence_state(worker, q, options, row["passage"])
            scores = {"blank": blank, "full_passage": full}
            _, scores["recipient_native_delta"] = blocks(
                worker, ids, write=h + native_delta, position=len(ids)-1)
            for method, states in mapped.items():
                for alpha in (1, 4, 8) if not method.endswith("_normalized") else (1, 4):
                    _, scores[f"{method}_{alpha}x"] = blocks(
                        worker, ids, write=h + alpha * states[i], position=len(ids)-1)
            hint_prefix = encode(worker, q, options, hint=True)
            framed = [*hint_prefix, neutral, *cue]
            pos = len(hint_prefix)
            other = lookup[pair, row["arm"] ^ 1, row["order_index"]]
            wanted = np.asarray(row["scores"])
            opposite = np.asarray(other["scores"])
            for key, soft in (
                ("blank_hint", None),
                ("hard_sender_letter", embeddings[wanted.argmax()]),
                ("soft_query_response", radius * unit(wanted @ embeddings)),
                ("opposite_soft_query_response", radius * unit(opposite @ embeddings)),
            ):
                _, scores[key] = blocks(worker, framed, soft=soft, position=pos)
            response = {}
            for key, logits in scores.items():
                ps = softmax(logits[letter_ids])
                response[key] = {"choice": options[int(ps.argmax())], "probs": ps.tolist()}
            response["donor_direct"] = {"choice":options[int(wanted.argmax())], "probs":wanted.tolist()}
            output.append({key: row[key] for key in ("pair", "arm", "order_index", "question", "answer", "options")}
                          | {"conditions": response})
        print(f"Diagnosed passage topic {pair+1}/{len(LABELS)}", flush=True)
    Path("outputs/results_retrieved_text_diagnostic.json").write_text(
        json.dumps({"cases": output}, indent=2) + "\n")


def strength_check(root):
    worker = Worker(QWEN, "2B")
    letters = tokens(worker, LETTERS)
    records = json.loads((root / "source.json").read_text())
    lookup = {(r["pair"], r["arm"], r["order_index"]): r for r in records}
    native = np.stack([evidence_state(worker, q, options, passage)[0]
                       for q, passage, options in calibration(0, "generic")])
    with np.load(root / "source_calibration.npz") as archive:
        source = archive["0_generic"]
    held = np.asarray([r["delta"] for r in records])
    opposite = np.asarray([lookup[r["pair"], r["arm"] ^ 1, r["order_index"]]["delta"] for r in records])
    mappings = {
        "matched": projected(source[None], native[None], held[None])[0],
        "opposite": projected(source[None], native[None], opposite[None])[0],
        "shuffled": projected(source[None], native[None], held[None], shuffled=True)[0],
        "calibration_mean": np.repeat(native.mean(0, keepdims=True), len(held), axis=0),
    }
    rows = []
    for i, item in enumerate(records):
        ids = encode(worker, item["question"], item["options"])
        h, _ = blocks(worker, ids)
        outcomes = {}
        for name, vectors in mappings.items():
            _, logits = blocks(worker, ids, write=h + 4 * vectors[i], position=len(ids)-1)
            outcomes[name] = {"choice": item["options"][int(logits[letters].argmax())],
                              "probs": softmax(logits[letters]).tolist()}
        rows.append({key: item[key] for key in ("pair", "arm", "order_index", "options", "answer")} |
                    {"conditions": outcomes})
    Path("outputs/results_retrieved_text_strength_control.json").write_text(
        json.dumps({"gain": 4, "cases": rows}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("source", "target", "diagnose", "strength"), required=True)
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    {"source": source, "target": target, "diagnose": diagnose,
     "strength": strength_check}[args.stage](args.checkpoint_dir)
