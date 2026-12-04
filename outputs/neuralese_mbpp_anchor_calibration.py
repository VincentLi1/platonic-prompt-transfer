"""Select a public calibration map privately, then send only translated KV."""
import argparse
import json
from pathlib import Path
import random
from string import ascii_uppercase

import mlx.core as mx
import numpy as np

from neuralese_kv_pilot import (
    Frozen, datasets, mapped, pack_all, ridge_fit, upstream_helpers,
)
from neuralese_mbpp_examples import demonstrations
from neuralese_mbpp_scale import score

FEWSHOT = Path("outputs/results_neuralese_mbpp_examples.json")
RESULT = Path("outputs/results_neuralese_mbpp_anchors.json")
ANCHORS = {
    "split and join text": (
        "tokenize words", "split a sentence", "join characters",
        "combine string fragments", "divide into fields", "join tokens with a separator",
    ),
    "remove and replace text": (
        "remove a substring", "filter characters", "strip whitespace",
        "replace all occurrences", "skip selected indices", "delete punctuation",
    ),
    "parse, reformat, or compare text": (
        "reformat a timestamp", "check endpoints", "compare string positions",
        "transform written formats", "find prefix or suffix", "rearrange fields",
    ),
    "count items in a collection": (
        "count matching objects", "compute a frequency", "count truthy items",
        "tally a chosen element", "count repetitions", "count membership",
    ),
    "collection lengths and comparisons": (
        "compare sequence lengths", "inspect nested dimensions", "check equal sizes",
        "measure nested lists", "check all lengths", "select a shortest collection",
    ),
    "numeric minimum, maximum, and aggregation": (
        "find a minimum", "compare products", "select a numeric maximum",
        "take an aggregate", "multiply and compare", "select the smallest result",
    ),
    "arithmetic and geometry formulas": (
        "compute a perimeter", "substitute operands", "evaluate a formula",
        "compute a circumference", "calculate a metric", "calculate a geometric quantity",
    ),
    "numeric boundaries and rounding": (
        "find the next value", "round to an integer", "compare against a threshold",
        "find a strictly greater square", "search for a bound", "calculate a ceiling",
    ),
}
REPEATS = 8


def anchor_texts():
    return [f"Code:\n# Python operation: {term}.\n# Write a function that performs this operation."
            for terms in ANCHORS.values() for term in terms]


def private_choice(donor, spec, groups):
    menu = "\n".join(f"{letter}. {label}" for letter, label in zip(ascii_uppercase, groups))
    msg = ("Pick the single best category for this Python task. Reply with its letter only.\n\n"
           + spec.split("\n", 1)[0] + "\n\n" + menu)
    chat = donor.tokenizer.apply_chat_template([{"role": "user", "content": msg}],
                                               tokenize=False, add_generation_prompt=True)
    ids = donor.ids(chat)
    choices = []
    for letter in ascii_uppercase[:len(groups)]:
        full = donor.ids(chat + letter)
        assert full[:-1] == ids, (letter, full[-5:], ids[-5:])
        choices.append(full[-1])
    logits = donor.model(mx.array([ids]))[0, -1].astype(mx.float32)
    return int(mx.argmax(logits[mx.array(choices)]))


def choice_likelihood(donor, prefix, suffix):
    logits = donor.model(mx.array([prefix + suffix]))[0, len(prefix)-1:-1].astype(mx.float32)
    # Score the words themselves and avoid preference for a fixed menu letter.
    return float((mx.take_along_axis(logits, mx.array(suffix)[:, None], axis=-1)[:, 0]
                  - mx.logsumexp(logits, axis=-1)).mean())


def select_scored(root, rows):
    donor = Frozen("0.5B")
    groups = tuple(ANCHORS)
    suffixes = [donor.ids(" " + group) for group in groups]
    frame = "Task: {}\nPython operation category:"
    prior = np.array([choice_likelihood(donor, donor.ids(frame.format("")), ids) for ids in suffixes])
    selections = []
    for row in rows:
        task = row["spec"].split("\n", 1)[0].removeprefix("# Task: ")
        prefix = donor.ids(frame.format(task))
        posterior = np.array([choice_likelihood(donor, prefix, ids) for ids in suffixes])
        selections.append(int(np.argmax(posterior - prior)))
    (root / "scored_anchor_private_choices.json").write_text(json.dumps(selections) + "\n")
    print(dict(zip((r["id"] for r in rows), (groups[i] for i in selections))), flush=True)


def capture(root, rows, stage, helpers):
    model = Frozen("0.5B" if stage == "anchor_source" else "1.5B")
    vectors = pack_all(model, anchor_texts())
    np.save(root / f"{stage}.npy", vectors)
    if stage == "anchor_source":
        groups = tuple(ANCHORS)
        selections = [private_choice(model, row["spec"], groups) for row in rows]
        (root / "anchor_private_choices.json").write_text(json.dumps(selections) + "\n")
        print(dict(zip((r["id"] for r in rows), (groups[i] for i in selections))), flush=True)
    else:
        generic, *_ = datasets(root, helpers)
        np.save(root / "anchor_target_generic.npy", pack_all(model, generic))


def send(root, prefix):
    groups = list(ANCHORS)
    width = len(next(iter(ANCHORS.values())))
    chosen = json.loads((root / f"{prefix}anchor_private_choices.json").read_text())
    rng = random.Random(92615)
    other = [rng.choice([j for j in range(len(groups)) if i != j]) for i in chosen]
    masks = set(chosen + other)
    source_bank = np.load(root / "anchor_source.npy", mmap_mode="r")
    target_bank = np.load(root / "anchor_target.npy", mmap_mode="r")
    source_fit = np.load(root / "source_fit.npy", mmap_mode="r")
    target_fit = np.load(root / "anchor_target_generic.npy", mmap_mode="r")
    specs = np.load(root / "fewshot_5.npy", mmap_mode="r")
    maps = {}
    for index in sorted(masks):
        sl = slice(index*width, (index+1)*width)
        xs = np.concatenate([source_fit, np.repeat(source_bank[sl], REPEATS, axis=0)])
        ys = np.concatenate([target_fit, np.repeat(target_bank[sl], REPEATS, axis=0)])
        maps[index] = ridge_fit(xs, ys)
        del xs, ys
        print(f"Fitted map for {groups[index]}", flush=True)
    messages, controls, solo = [], [], []
    for i, (match, mismatch) in enumerate(zip(chosen, other, strict=True)):
        messages.append(mapped(specs[i], maps[match]))
        controls.append(mapped(specs[i], maps[mismatch]))
        sl = slice(match*width, (match+1)*width)
        solo.append(mapped(source_bank[sl].mean(axis=0), maps[match]))
    for name, arrays in [("selected", messages), ("other_group", controls), ("anchor_only", solo)]:
        np.save(root / f"{prefix}anchor_message_{name}.npy", np.stack(arrays))
    (root / f"{prefix}anchor_control_choices.json").write_text(json.dumps(other) + "\n")


def receive(root, rows, helpers, prefix):
    worker = Frozen("1.5B")
    messages = {
        name: np.load(root / f"{prefix}anchor_message_{name}.npy", mmap_mode="r")
        for name in ("selected", "other_group", "anchor_only")
    }
    predictions = []
    for i, row in enumerate(rows):
        header = worker.ids("\n" + row["header"])
        outcomes = {"generic": row["conditions"]["mapped_64_5"]}
        for name, packet in messages.items():
            raw, _ = worker.generate(header, worker.inject(packet[i]))
            code = helpers["clean_generated_body"](row["header"], raw)
            outcomes[name] = score(code, row)
        predictions.append({"task_id": row["id"], "conditions": outcomes})
        print(row["id"], {k: v["pass"] for k, v in outcomes.items()}, flush=True)

    # Join analysis metadata only after generation. The receiver never reads these labels as input.
    groups = list(ANCHORS)
    chosen = json.loads((root / f"{prefix}anchor_private_choices.json").read_text())
    other = json.loads((root / f"{prefix}anchor_control_choices.json").read_text())
    for row, match, mismatch in zip(predictions, chosen, other, strict=True):
        row.update({"private_anchor_group": groups[match], "other_anchor_group": groups[mismatch]})
    summary = {
        name: {key: sum(row["conditions"][name][key] for row in predictions)
               for key in ("seen", "all_held_out", "pass")}
        for name in predictions[0]["conditions"]
    }
    result = RESULT.with_stem(RESULT.stem + "_scored") if prefix else RESULT
    result.write_text(json.dumps({"summary": summary, "anchor_bank": ANCHORS, "cases": predictions}, indent=2) + "\n")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("anchor_source", "anchor_target", "send", "receive",
                                            "select_scored", "send_scored", "receive_scored"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    if FEWSHOT.exists():
        rows = json.loads(FEWSHOT.read_text())["cases"]
        assert [r["id"] for r in rows] == list(demonstrations())
    elif args.stage in ("anchor_source", "anchor_target"):
        scale = {r["id"]: r for r in json.loads(Path("outputs/results_neuralese_mbpp_scale.json").read_text())["cases"]}
        rows = [scale[key] for key in demonstrations()]
    else:
        raise SystemExit("Complete the five-example evaluation first.")
    prefix = "scored_" if args.stage.endswith("_scored") else ""
    if args.stage in ("anchor_source", "anchor_target"):
        capture(args.checkpoint_dir, rows, args.stage, upstream_helpers())
    elif args.stage == "select_scored":
        select_scored(args.checkpoint_dir, rows)
    elif args.stage.startswith("send"):
        send(args.checkpoint_dir, prefix)
    else:
        receive(args.checkpoint_dir, rows, upstream_helpers(), prefix)


if __name__ == "__main__":
    main()
