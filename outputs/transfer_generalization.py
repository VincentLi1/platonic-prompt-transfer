"""Test typed bulletin transfer across model families and reusable policy loading."""
import argparse
import fcntl
import json
from pathlib import Path
import random
import re

import numpy as np
from tokenizers import Tokenizer
import torch

import reusable_context_bank as bulletin
from command_semantics import WORK, OUT
from reproduce_platos_key import Model, alignment
from stream_recent_models import StreamedRecentModel


FAMILIES = ("smol", "lfm")
RULES = ("billing", "shipping", "returns", "account")
DECISIONS = ("accept", "defer", "review", "reject")
QUEUES = ("red", "blue", "green", "gold")


def tokenizer(key):
    if key in FAMILIES:
        return Tokenizer.from_file(str(WORK / key / "tokenizer.json"))
    return bulletin.tokenizer_for(key)


def model(key):
    if key == "smol":
        return Model(key, WORK, "mps", 4)
    if key == "lfm":
        return StreamedRecentModel(key, WORK, 4)
    return bulletin.model_for(key)


def encode_values(t, text, pattern):
    encoded = t.encode(text, add_special_tokens=False)
    positions = []
    for match in re.finditer(pattern, text, re.MULTILINE):
        start, end = match.span(1)
        positions.append(max(i for i, (a, b) in enumerate(encoded.offsets) if a < end and b > start))
    return encoded.ids, positions


def bulletin_capture(key, directory):
    t = tokenizer(key)
    rows = [paper for case in bulletin.build_data() for paper in case["papers"]]
    encoded = []
    for paper in rows:
        ids, positions = encode_values(t, paper, r"^\w+ (?:director|destination): (\w+)$")
        assert len(positions) == 12
        encoded.append((ids, positions))
    states = capture(key, encoded)
    np.save(directory / f"bulletin_{key}.npy", states)


def capture(key, encoded):
    prompts, positions = zip(*encoded)
    if key == "smol":
        options = {"capture": True, "capture_layers": (0,)}
    elif key == "qwen7":
        options = {"capture_layers": (0,)}
    else:
        options = {"capture_layer": (0,)}
    worker = model(key)
    _, _, data = worker.score(prompts, positions, [[0]] * len(prompts), capture_only=True, **options)
    return np.asarray(data[0], dtype=np.float32)


def fit_map(source, target, n):
    a = source[:n].reshape(-1, source.shape[-1]).astype(np.float64)
    b = target[:n].reshape(-1, target.shape[-1]).astype(np.float64)
    return alignment(a, b)(source).astype(np.float32)


def bulletin_transfer(directory):
    t = tokenizer("qwen7")
    dataset = bulletin.build_data()
    target_path = WORK / "reusable_context_bank_checkpoints/qwen7.npz"
    target = np.asarray(bulletin.read_spans(target_path))
    n = 2 * sum(case["split"] == "train" for case in dataset)
    for key in FAMILIES:
        source = np.load(directory / f"bulletin_{key}.npy")
        states = np.concatenate([fit_map(source[:, s], target[:, s], n)
                                 for s in (slice(0, 6), slice(6, 12))], axis=1)
        jobs = []
        for case in dataset:
            if case["split"] != "test":
                continue
            for question in case["questions"]:
                prompt = bulletin.clarified_prompt(case["blank"], question)
                ids, slots = bulletin.encode_table(t, prompt)
                for arm, gold in enumerate(question["targets"]):
                    jobs.append((ids, slots, states[case["id"] * 2 + arm], gold, question["kind"]))
        print(f"Scoring {key} → qwen7 on {len(jobs)} bulletin prompts", flush=True)
        score_jobs(directory, f"bulletin_{key}_qwen7", "qwen7", jobs, "Director:", bulletin.HOLDERS, 48)


def policy_records(assignments):
    return "\n".join(f"{name} outcome: {decision}" for name, decision in zip(RULES, assignments))


def policy_data():
    import itertools

    assignments = list(itertools.permutations(DECISIONS))
    random.Random(221128).shuffle(assignments)
    pairs = []
    while assignments:
        first = assignments.pop()
        second = first[2:] + first[:2]
        assignments.remove(second)
        assert all(a != b for a, b in zip(first, second))
        pairs.append((first, second))
    return pairs


def policy_capture(directory):
    rows = [policy_records(arm) for pair in policy_data() for arm in pair]
    for key in ("smol", "qwen15"):
        t = tokenizer(key)
        encoded = []
        for rows_only in rows:
            full = "Support policy\nUse only the following routing rules for support tickets.\n\n" + rows_only
            ids, slots = encode_values(t, full + "\nEND POLICY", r"^\w+ outcome: (\w+)$")
            assert len(slots) == 4
            encoded.append((ids, slots + [len(ids) - 1]))
        np.save(directory / f"policy_{key}.npy", capture(key, encoded))
        torch.mps.empty_cache()


def policy_score(directory):
    t = tokenizer("qwen15")
    source, target = [np.load(directory / f"policy_{key}.npy") for key in ("smol", "qwen15")]
    typed = fit_map(source[:, :4], target[:, :4], 12)
    final = fit_map(source[:, 4:], target[:, 4:], 12)
    for method in ("full", "compact", "typed", "typed_blank", "opaque", "opaque_blank"):
        jobs = []
        for index, pair in enumerate(policy_data()):
            if index < 6:
                continue
            for name_index, name in enumerate(RULES):
                for arm, outcomes in enumerate(pair):
                    table = policy_records(outcomes)
                    if method in ("opaque", "opaque_blank"):
                        table = ""
                    elif method in ("typed", "typed_blank"):
                        table = policy_records(("unknown",) * 4)
                    header = "Support policy\nUse only the following routing rules for support tickets.\n\n"
                    if method == "full":
                        header += ("Administrative note: Record each ticket in the team's activity log. "
                                   "Keep case numbers available for the weekly audit. "
                                   "The archive stores completed requests separately from open requests.\n\n")
                    preface = header + table + "\nEND POLICY"
                    query = f"\n\nA ticket has category {name}. Give only its policy outcome.\nOutcome:"
                    ids, slots = encode_values(t, preface + query, r"^\w+ outcome: (\w+)$")
                    bank_index = index * 2 + arm
                    if method == "typed":
                        patch = typed[bank_index]
                    elif method == "opaque":
                        slots = [len(t.encode(preface, add_special_tokens=False).ids) - 1]
                        assert ids[:slots[0]+1] == t.encode(preface, add_special_tokens=False).ids
                        patch = final[bank_index]
                    else:
                        patch = None
                    jobs.append((ids, slots or [len(ids)-1], patch, outcomes[name_index], name))
        print(f"Scoring policy {method} on {len(jobs)} requests", flush=True)
        score_jobs(directory, f"policy_{method}", "qwen15", jobs, "Outcome:", DECISIONS, 48)


def priority_data():
    import itertools

    candidates = list(itertools.permutations(("1", "2", "3", "4")))
    random.Random(221129).shuffle(candidates)
    pairs = []
    while candidates:
        a = candidates.pop()
        b = tuple(str(5 - int(v)) for v in a)
        candidates.remove(b)
        pairs.append((a, b))
    return pairs


def priority_records(values):
    return "\n".join(f"{q} priority: {v}" for q, v in zip(QUEUES, values))


def priority_capture(directory, keys=("smol", "qwen15")):
    rows = [priority_records(values) for pair in priority_data() for values in pair]
    for key in keys:
        t = tokenizer(key)
        encoded = [encode_values(t, row, r"^\w+ priority: (\w+)$") for row in rows]
        assert all(len(slots) == 4 for _, slots in encoded)
        np.save(directory / f"priority_{key}.npy", capture(key, encoded))
        torch.mps.empty_cache()


def priority_score(directory, recipient="qwen15"):
    t = tokenizer(recipient)
    source, target = [np.load(directory / f"priority_{key}.npy") for key in ("smol", recipient)]
    mapped = fit_map(source, target, 12)
    name = "priority" if recipient == "qwen15" else "priority_qwen7"
    for method in ("full", "compact", "typed", "blank"):
        jobs = []
        for index, pair in enumerate(priority_data()):
            if index < 6:
                continue
            for left, right in ((0, 1), (2, 0), (1, 3), (3, 2)):
                for arm, values in enumerate(pair):
                    displayed = ("unknown",) * 4 if method in ("typed", "blank") else values
                    prompt = (
                        "Choose the queue with the smaller priority number. Answer with just its color.\n"
                        "Example: violet priority: 2, orange priority: 4. Queue: violet\n\n"
                    )
                    if method == "full":
                        prompt += (
                            "Shift note: Log task arrivals in the shared register. "
                            "Bring spare labels to the afternoon meeting. "
                            "Use the archive for last month's minutes.\n\n"
                        )
                    prompt += (priority_records(displayed)
                               + f"\n\nBoth {QUEUES[left]} and {QUEUES[right]} are waiting. Queue:")
                    ids, slots = encode_values(t, prompt, r"^\w+ priority: (\w+)$")
                    gold = QUEUES[left] if int(values[left]) < int(values[right]) else QUEUES[right]
                    patch = mapped[index * 2 + arm] if method == "typed" else None
                    jobs.append((ids, slots, patch, gold, f"{QUEUES[left]} vs {QUEUES[right]}"))
        print(f"Scoring priority {method} on {len(jobs)} requests", flush=True)
        score_jobs(directory, f"{name}_{method}", recipient, jobs, "Queue:", QUEUES, 48)


def score_jobs(directory, name, key, jobs, suffix, choices, chunk):
    t = tokenizer(key)
    prefix = t.encode(suffix, add_special_tokens=False).ids
    answers = [t.encode(f"{suffix} {v}", add_special_tokens=False).ids for v in choices]
    assert all(x[:-1] == prefix for x in answers)
    labels = [x[-1] for x in answers]
    results = []
    for start in range(0, len(jobs), chunk):
        ids, slots, patches, gold, kinds = zip(*jobs[start:start+chunk])
        options = {} if patches[0] is None else {"patch_layer": 0, "replacements": patches}
        worker = model(key)
        _, predictions, extra = worker.score(ids, slots, [[labels[0]]] * len(ids),
                                             candidate_ids=labels, **options)
        for token, logp, answer, kind, prompt in zip(predictions, extra["candidate_log_probs"], gold, kinds, ids):
            results.append({"answer": answer, "type": kind, "greedy": t.decode([int(token)]).strip(),
                            "candidate": choices[np.argmax(logp)], "tokens": len(prompt)})
    (directory / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")


def summarize(directory):
    methods = {p.stem: json.loads(p.read_text()) for p in directory.glob("*.json")}
    summary = {}
    for method, rows in sorted(methods.items()):
        kinds = ("all", "direct", "join") if method.startswith("bulletin") else ("all",)
        summary[method] = {}
        for kind in kinds:
            results = [r for r in rows if kind == "all" or r["type"] == kind]
            pair_indices = range(0, len(results), 2)
            metrics = {}
            for metric in ("greedy", "candidate"):
                hits = [r[metric].casefold() == r["answer"].casefold() for r in results]
                metrics[metric] = {"individual": sum(hits), "paired": sum(hits[i] and hits[i+1] for i in pair_indices)}
            summary[method][kind] = {"n": len(results), **metrics,
                                     "mean_tokens": float(np.mean([r["tokens"] for r in results]))}
        print(method, summary[method], flush=True)
    (OUT / "results_transfer_generalization.json").write_text(
        json.dumps({"summary": summary, "predictions": methods, "policy_pairs": policy_data(),
                    "priority_pairs": priority_data()}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*")
    parser.add_argument("--stage")
    parser.add_argument("--checkpoint-dir", type=Path, default=WORK / "transfer_generalization_checkpoints")
    args = parser.parse_args()
    directory = args.checkpoint_dir
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage is None:
        import run_published_qwen_pair as runner

        runner.WORKER = Path(__file__).resolve()
        with (WORK / "qwen_pair_checkpoints/runner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for stage in args.stages:
                if fault := runner.run_stage(stage, directory, 75, bounded_prefix=True):
                    raise SystemExit(fault)
        return
    torch.set_num_threads(3)
    torch.mps.set_per_process_memory_fraction(.18)
    stages = {"capture_smol": lambda: bulletin_capture("smol", directory),
              "capture_lfm": lambda: bulletin_capture("lfm", directory),
              "bulletins": lambda: bulletin_transfer(directory),
              "policy_capture": lambda: policy_capture(directory),
              "policy_score": lambda: policy_score(directory),
              "priority_capture": lambda: priority_capture(directory),
              "priority_score": lambda: priority_score(directory),
              "priority_capture_qwen7": lambda: priority_capture(directory, ("qwen7",)),
              "priority_score_qwen7": lambda: priority_score(directory, "qwen7"),
              "summarize": lambda: summarize(directory)}
    stages[args.stage]()


if __name__ == "__main__":
    main()
