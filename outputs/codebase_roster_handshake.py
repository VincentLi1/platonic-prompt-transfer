"""Test a name-only calibration exchange on new registry-only counterfactuals."""
import argparse
import json
from pathlib import Path
import random

import mlx.core as mx
import numpy as np

from codebase_jcomm import name_calibration, unit
from codebase_latent_transfer import COLORS, Worker, build_code
from codebase_multiple_choice import multiple_choice, original_prompt
from codebase_transfer_diagnostics import QWEN, capture, cases, projected, read_donor, ROUTE_INSTRUCTION

ROOT = Path("work/codebase_roster_handshake")
ROSTERS = (
    ("coil", "beam", "spark", "mesh", "bolt", "wire"),
    ("crest", "ridge", "peak", "slope", "cliff", "shore"),
    ("drum", "horn", "flute", "bell", "piano", "brass"),
    ("vault", "gate", "door", "ramp", "rail", "stair"),
)
MODES = ("alpha", "beta", "gamma", "delta", "omega", "sigma")


def rows():
    rng = random.Random(87201)
    result = []
    for pair, names in enumerate(ROSTERS):
        values = rng.sample(COLORS, len(COLORS))
        first = rng.sample(range(len(names)), len(names))
        query, other = rng.sample(range(len(MODES)), 2)
        second = first.copy()
        second[query], second[other] = second[other], second[query]
        for arm, routes in enumerate((first, second)):
            result.append({"pair": pair, "arm": arm, "names": names, "modes": MODES,
                           "values": values, "routes": routes, "query": query})
    for a, b in zip(result[::2], result[1::2]):
        q = a["query"]
        assert a["values"] == b["values"] and a["routes"][q] != b["routes"][q]
        assert build_code(a, blank=True) == build_code(b, blank=True)
    return result


def calibrated_names(worker):
    for name in (word for roster in ROSTERS for word in roster):
        assert len(worker.t.encode(" " + name, add_special_tokens=False)) == 1, name
    return np.stack([name_calibration(worker, names) for names in ROSTERS])


def source(root):
    worker = Worker(QWEN, "0.8B")
    anchors = calibrated_names(worker)
    states = capture(worker, rows(), "short")
    np.savez(root / "donor.npz", anchors=anchors, states=states)


def evaluate(root):
    worker = Worker(QWEN, "2B")
    train, old_test, _ = cases()
    tests = rows()
    assert not (set(word for roster in ROSTERS for word in roster)
                & (set(train[0]["names"]) | set(old_test[0]["names"])))
    anchors_t = calibrated_names(worker)
    native = capture(worker, tests, "short")
    train_target = capture(worker, train, "short")
    base = read_donor(QWEN)["short"][:len(train)]
    with np.load(root / "donor.npz") as data:
        anchors_s, held = data["anchors"], data["states"]
    ordinary = projected(base, train_target, held)
    results, probes = [], []
    for i, row in enumerate(tests):
        pair, arm = row["pair"], row["arm"]
        q = row["query"]
        mode = MODES[q]
        name = row["names"][row["routes"][q]]
        color = row["values"][row["routes"][q]]
        wrong = (pair + 1) % len(ROSTERS)
        registry = held[i:i+1, 6:]
        fitted = projected(anchors_s[pair], anchors_t[pair], registry)[0]
        mismatched = projected(anchors_s[wrong], anchors_t[wrong], registry)[0]
        shuffled = projected(anchors_s[pair], anchors_t[pair], registry, shuffled=True)[0]
        other_arm = projected(anchors_s[pair], anchors_t[pair], held[(i ^ 1): (i ^ 1) + 1, 6:])[0]
        def bank(registry_states):
            return np.concatenate((ordinary[i, :6], registry_states), axis=0)

        conditions = {"blank": None, "full_source": None, "ordinary": ordinary[i],
                      "shared_roster": bank(fitted), "wrong_roster": bank(mismatched),
                      "shuffled_shared_roster": bank(shuffled), "opposite_registry": bank(other_arm),
                      "self": native[i]}
        reference = anchors_s[pair].mean(0)
        center = reference.mean(0)
        names_pred = (unit(registry[0] - center) @ unit(reference - center).T).argmax(-1)
        probes.append({"pair": pair, "arm": arm,
                       "expected": [row["names"][j] for j in row["routes"]],
                       "predicted": [row["names"][int(j)] for j in names_pred]})
        specs = (("route", f'Which function is stored in HANDLERS under the key "{mode}"?',
                  row["names"], name, ROUTE_INSTRUCTION),
                 ("join", f'What color does run("{mode}") return?', COLORS, color,
                  "Read the Python files and answer with one color word. Follow the code exactly. "
                  "A dictionary can select a function defined in another file."))
        scaffold, full = build_code(row, blank=True), build_code(row)
        for j, (task, question, options, expected, instruction) in enumerate(specs):
            order = list(options)
            random.Random(1678 + 31 * pair + j).shuffle(order)
            output = {}
            for key, patch in conditions.items():
                code = full if key == "full_source" else scaffold
                output[key] = {
                    "constrained_original": original_prompt(worker, code, question, instruction, options, patch),
                    "multiple_choice": [multiple_choice(worker, code, question, menu, patch)
                                        for menu in (order, order[::-1])],
                }
            results.append({"pair": pair, "arm": arm, "task": task, "expected": expected,
                            "question": question, "order": order, "conditions": output})
        print(f"Scored repo {i + 1}/{len(tests)}", flush=True)
    report = {"repositories": tests, "cases": results, "donor_name_probes": probes}
    Path("outputs/results_codebase_roster_handshake.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("source", "target"), required=True)
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    (source if args.stage == "source" else evaluate)(args.checkpoint_dir)
