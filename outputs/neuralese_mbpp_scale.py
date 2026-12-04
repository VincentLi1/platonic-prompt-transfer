"""Expand the seed-42 MBPP synthesis study with a paired donor-example ablation."""
import argparse
import json
from pathlib import Path
import random

import mlx.core as mx
import numpy as np

from neuralese_kv_pilot import (
    Frozen, check, datasets, mapped, pack_all, receiver_cache, ridge_fit, upstream_helpers,
)

N_CASES = 64
ORIGINAL = Path("outputs/results_neuralese_kv_pilot.json")
RESULT = Path("outputs/results_neuralese_mbpp_scale.json")


def donor_specs(row):
    description, _ = row["spec"].rsplit("\n# Example: ", 1)
    return "Code:\n" + description, "Code:\n" + row["spec"]


def source(root, rows):
    worker = Frozen("0.5B")
    for index, name in enumerate(("description", "example")):
        np.save(root / f"scale_{name}.npy", pack_all(worker, [donor_specs(row)[index] for row in rows]))


def score(code, row):
    tests = row["core"] + row["edge"]
    statuses = [check(code, [test], row["imports"]) for test in tests]
    return {
        "code": code,
        "assertions": statuses,
        "seen": statuses[0],
        "all_held_out": all(statuses[1:]),
        "pass": all(statuses) and check(code, tests, row["imports"]),
    }


def target(root, rows, calibration, helpers):
    worker = Frozen("1.5B")
    maps = ridge_fit(np.load(root / "source_fit.npy", mmap_mode="r"), pack_all(worker, calibration))
    source_captures = {
        name: np.load(root / f"scale_{name}.npy", mmap_mode="r")
        for name in ("description", "example")
    }
    original = {row["id"]: row for row in json.loads(ORIGINAL.read_text())["generation"]
                if row["suite"] == "mbpp"}
    # A nonzero rotation with a fixed seed assigns a different donor task to every row.
    rng = random.Random(84257)
    order = list(range(len(rows)))
    rng.shuffle(order)
    shuffled = dict(zip(order, order[1:] + order[:1], strict=True))
    output = []
    for idx, row in enumerate(rows):
        header = "\n" + row["header"]
        header_ids = worker.ids(header)
        full_ids = worker.ids(row["spec"] + header)
        fresh = lambda: receiver_cache(worker.model.layers)
        native = lambda: worker.inject(worker.get(row["spec"]))
        conditions = {
            "text": (full_ids, fresh),
            "native_64": (header_ids, native),
            "donor_description": (header_ids, lambda: worker.inject(
                mapped(source_captures["description"][idx], maps))),
            "donor_example": (header_ids, lambda: worker.inject(
                mapped(source_captures["example"][idx], maps))),
            "shuffled": (header_ids, lambda: worker.inject(
                mapped(source_captures["example"][shuffled[idx]], maps))),
        }
        predictions = {}
        for name, (prompt, cache) in conditions.items():
            old_name = {"text": "text", "native_64": "native_64", "donor_example": "donor_64"}.get(name)
            if row["id"] in original and old_name:
                code = original[row["id"]]["conditions"][old_name]["code"]
            else:
                raw, _ = worker.generate(prompt, cache())
                code = helpers["clean_generated_body"](row["header"], raw)
            predictions[name] = score(code, row)
        output.append({**row, "shuffled_donor_id": rows[shuffled[idx]]["id"], "conditions": predictions})
        print(idx + 1, row["id"], {name: pred["pass"] for name, pred in predictions.items()}, flush=True)
        if (idx + 1) % 8 == 0:
            (root / "scale_partial.json").write_text(json.dumps(output, indent=2) + "\n")
    summary = {}
    for name in output[0]["conditions"]:
        preds = [row["conditions"][name] for row in output]
        summary[name] = {
            key: sum(pred[key] for pred in preds) for key in ("pass", "seen", "all_held_out")
        } | {
            "seen_but_not_all_held_out": sum(pred["seen"] and not pred["all_held_out"] for pred in preds),
            "held_out_assertions_passed": sum(sum(pred["assertions"][1:]) for pred in preds),
            "held_out_assertions_total": sum(len(pred["assertions"]) - 1 for pred in preds),
        }
    RESULT.write_text(json.dumps({"summary": summary, "cases": output}, indent=2) + "\n")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("source", "target"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    helpers = upstream_helpers()
    calibration, rows, *_ = datasets(args.checkpoint_dir, helpers, generation_count=N_CASES)
    if args.stage == "source":
        source(args.checkpoint_dir, rows)
    else:
        target(args.checkpoint_dir, rows, calibration, helpers)


if __name__ == "__main__":
    main()
