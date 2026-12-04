"""Test donor-only examples and one targeted repair round on prior spec pairs."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from neuralese_kv_pilot import (
    Frozen, check, datasets, mapped, pack_all, receiver_cache, ridge_fit, upstream_helpers,
)

ORIGINAL = Path("outputs/results_neuralese_kv_pilot.json")
RESULT = Path("outputs/results_neuralese_kv_repair.json")


def material(row):
    # The synthetic test expressions all have this generated assertion format.
    call = row["edge"][0].removeprefix("assert ").rsplit(" == ", 1)[0]
    question = f"What exactly should {call} return? Preserve the behavior for ordinary inputs."
    example = "\n# Example: ".join(test.removeprefix("assert ") for test in (row["core"][0], row["edge"][0]))
    spec_with_examples = f"{row['spec']}\n# Example: {example}"
    targeted = f"{row['spec']}\n# Follow-up question: {question}\n# Answer according to the specification."
    targeted_examples = f"{spec_with_examples}\n# Follow-up question: {question}\n# Answer according to the specification."
    draft = row["conditions"]["donor_64"]["code"].rstrip()
    commented_draft = "\n".join("# " + line for line in draft.splitlines())
    repair = (f"\n# Previous attempt:\n{commented_draft}\n"
              f"# A test on {call} failed. Revise the implementation. {question}\n{row['header']}")
    return {"call": call, "question": question, "repair": repair, "examples": spec_with_examples,
            "query": targeted, "query_examples": targeted_examples}


def source(root, rows):
    worker = Frozen("0.5B")
    for condition in ("examples", "query", "query_examples"):
        texts = ["Code:\n" + material(row)[condition] for row in rows]
        np.save(root / f"repair_{condition}.npy", pack_all(worker, texts))


def score(code, row):
    own_edge = check(code, row["edge"], [])
    core = check(code, row["core"], [])
    return {
        "core": core,
        "edge": own_edge,
        "pass": core and own_edge and check(code, row["core"] + row["edge"], []),
    }


def target(root, rows, fit, helpers):
    worker = Frozen("1.5B")
    print("Fitting the original bridge", flush=True)
    maps = ridge_fit(np.load(root / "source_fit.npy", mmap_mode="r"), pack_all(worker, fit))
    captures = {
        name: np.load(root / f"repair_{name}.npy", mmap_mode="r")
        for name in ("examples", "query", "query_examples")
    }
    captures["original"] = np.load(root / "source_specs.npy", mmap_mode="r")[-len(rows):]
    output = []
    for idx, row in enumerate(rows):
        prompts = material(row)
        repair_ids = worker.ids(prompts["repair"])
        first_ids = worker.ids("\n" + row["header"])
        configurations = [
            ("first_shot_examples", first_ids, "examples", idx),
            ("feedback_only", repair_ids, None, idx),
            ("replay_original_cache", repair_ids, "original", idx),
            ("repair_examples_without_query", repair_ids, "examples", idx),
            ("repair_targeted_query", repair_ids, "query", idx),
            ("repair_query_with_examples", repair_ids, "query_examples", idx),
            ("repair_opposite_query_with_examples", repair_ids, "query_examples", idx ^ 1),
            ("repair_full_text", worker.ids(row["spec"] + prompts["repair"]), None, idx),
        ]
        results = {"first_shot_original": row["conditions"]["donor_64"]}
        for name, ids, capture, sender in configurations:
            cache = (worker.inject(mapped(captures[capture][sender], maps)) if capture else
                     receiver_cache(worker.model.layers))
            text, tokens = worker.generate(ids, cache)
            code = helpers["clean_generated_body"](row["header"], text)
            results[name] = {"code": code, "generated_tokens": tokens, **score(code, row)}
        output.append({**{name: row[name] for name in ("id", "spec", "header", "core", "edge")},
                       "messages": prompts, "conditions": results})
        print(row["id"], {k: (v["core"], v["edge"], v["pass"]) for k, v in results.items()}, flush=True)
    summary = {
        name: {key: sum(row["conditions"][name][key] for row in output) for key in ("core", "edge", "pass")}
        | {"both_versions_pass": sum(
            a["conditions"][name]["pass"] and b["conditions"][name]["pass"]
            for a, b in zip(output[::2], output[1::2])
        )}
        for name in output[0]["conditions"]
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
    rows = [row for row in json.loads(ORIGINAL.read_text())["generation"] if row["suite"] == "counterfactual"]
    assert len(rows) == 12 and all(a["id"].endswith("-0") and a["id"][:-1] == b["id"][:-1]
                                   for a, b in zip(rows[::2], rows[1::2]))
    if args.stage == "source":
        source(args.checkpoint_dir, rows)
    else:
        helpers = upstream_helpers()
        fit, *_ = datasets(args.checkpoint_dir, helpers)
        target(args.checkpoint_dir, rows, fit, helpers)


if __name__ == "__main__":
    main()
