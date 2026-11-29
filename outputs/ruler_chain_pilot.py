"""Short RULER-inspired test of reusable bindings and variable links."""
import argparse
import fcntl
import json
from pathlib import Path
import random

import numpy as np
import torch

from transfer_generalization import WORK, capture, encode_values, fit_map, model, tokenizer


GROUPS = (("Alpha", "Beta", "Gamma"), ("Delta", "Echo", "Foxtrot"),
          ("Lima", "Tango", "Romeo"))
LABELS = ("red", "blue", "green")
RULE = r"^VAR \w+ = (\w+)$"
TRAIN = 8


def make_cases():
    rng = random.Random(76128)
    cases = []
    seen = set()
    while len(cases) < TRAIN + 6:
        labels = rng.sample(LABELS, 3)
        link1 = rng.sample(GROUPS[0], 3)
        link2 = rng.sample(GROUPS[1], 3)
        # Change the root bindings and both edge tables. Together the changes
        # amount to a different color for every queried terminal variable.
        other1 = link1[1:] + link1[:1]
        roots = [link1[GROUPS[1].index(v)] for v in link2]
        shifted_roots = [GROUPS[0][(GROUPS[0].index(v) + 1) % 3] for v in roots]
        other2 = [GROUPS[1][other1.index(v)] for v in shifted_roots]
        pair = [(labels, link1, link2), (labels[1:] + labels[:1], other1, other2)]
        keys = {tuple(tuple(group) for group in arm) for arm in pair}
        if seen & keys:
            continue
        seen.update(keys)
        expected = [[colors[GROUPS[0].index(links[GROUPS[1].index(v)])] for v in ends]
                    for colors, links, ends in pair]
        assert all(a != b for a, b in zip(*expected))
        cases.append((pair, expected))
    return cases


def declarations(assignment, full):
    lines = [f"VAR {key} = {value}" for group, values in zip(GROUPS, assignment)
             for key, value in zip(group, values)]
    if full:
        noise = ("The inventory ledger was signed. The office window was open. "
                 "A delivery arrived after the afternoon meeting.")
        return ("\n" + noise + "\n").join(lines)
    return "\n".join(lines)


def collect(key, directory):
    t = tokenizer(key)
    data = [assignment for pair, _ in make_cases() for assignment in pair]
    encoded = [encode_values(t, declarations(d, full=key == "smol"), RULE) for d in data]
    assert all(len(slots) == 9 for _, slots in encoded)
    np.save(directory / f"{key}.npy", capture(key, encoded))


def score(directory):
    t = tokenizer("qwen7")
    encode = lambda s: t.encode(s, add_special_tokens=False).ids
    source, target = [np.load(directory / f"{key}.npy") for key in ("smol", "qwen7")]
    mapped = np.concatenate([fit_map(source[:, p], target[:, p], 2 * TRAIN)
                             for p in (slice(0, 3), slice(3, 9))], axis=1)
    labels = [encode("Color: " + v) for v in LABELS]
    assert all(row[:-1] == encode("Color:") for row in labels)
    labels = [x[-1] for x in labels]
    report = {}
    for methods, layer in ((("full", "compact", "blank"), None), (("typed", "wrong_donor"), 0)):
        jobs = []
        for method in methods:
            for i, (pair, expected) in enumerate(make_cases()[TRAIN:], TRAIN):
                for k in (0, 1):
                    for arm, assignment in enumerate(pair):
                        shown = assignment if method in ("full", "compact") else (("unknown",)*3,)*3
                        prefix = declarations(shown, full=method == "full")
                        prompt = (
                            "Follow variable assignments until you find a color. Return only the color.\n"
                            "Example: Aqua = violet, Olive = Aqua, Jade = Olive. Jade's color is violet.\n\n"
                            + prefix + f"\n\nQuestion: What color is assigned to {GROUPS[2][k]}?\nColor:"
                        )
                        ids, slots = encode_values(t, prompt, RULE)
                        gold = expected[arm][k]
                        assert len(slots) == 9 and encode(prompt + " " + gold) == ids + [labels[LABELS.index(gold)]]
                        patch = mapped[2*i + (1-arm if method == "wrong_donor" else arm)]
                        jobs.append((method, i, arm, GROUPS[2][k], gold, ids, slots, patch))
        limit = 36
        for start in range(0, len(jobs), limit):
            batch = jobs[start:start+limit]
            ids, slots, patches = ([j[i] for j in batch] for i in (5, 6, 7))
            options = {} if layer is None else {"patch_layer": layer, "replacements": patches}
            print(f"Scoring {methods} batch {start//limit + 1}", flush=True)
            _, first, extra = model("qwen7").score(ids, slots, [[labels[0]]]*len(ids),
                                                   candidate_ids=labels, **options)
            for j, token, lp in zip(batch, first, extra["candidate_log_probs"]):
                method, case, arm, query, gold, ids, _, _ = j
                report.setdefault(method, []).append({"case": case, "query": query, "arm": arm, "expected": gold,
                    "greedy": t.decode([int(token)]).strip(), "choice": LABELS[int(np.argmax(lp))], "tokens": len(ids)})
    summary = {}
    for method, rows in report.items():
        summary[method] = {"n": len(rows), "mean_input_tokens": float(np.mean([r["tokens"] for r in rows]))}
        for metric in ("greedy", "choice"):
            hits = [r[metric].casefold() == r["expected"] for r in rows]
            summary[method][metric] = {"individual": sum(hits), "paired": sum(a and b for a,b in zip(hits[::2], hits[1::2]))}
    result = {"summary": summary, "predictions": report, "values": make_cases()[TRAIN:], "variables": GROUPS}
    Path("outputs/results_ruler_chain_pilot.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*")
    parser.add_argument("--stage")
    parser.add_argument("--checkpoint-dir", type=Path, default=WORK / "ruler_chain_pilot")
    args = parser.parse_args()
    directory = args.checkpoint_dir
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage is None:
        import run_published_qwen_pair as runner

        runner.WORKER = Path(__file__).resolve()
        (WORK / "qwen_pair_checkpoints").mkdir(parents=True, exist_ok=True)
        with (WORK / "qwen_pair_checkpoints/runner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for stage in args.stages or ("smol", "qwen7", "score"):
                if fault := runner.run_stage(stage, directory, 75, bounded_prefix=True):
                    raise SystemExit(fault)
        return
    torch.set_num_threads(3)
    torch.mps.set_per_process_memory_fraction(.18)
    if args.stage == "score":
        score(directory)
    else:
        collect(args.stage, directory)


if __name__ == "__main__":
    main()
