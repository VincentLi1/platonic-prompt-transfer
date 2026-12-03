"""Test code-token and identifier-frequency calibration on the Qwen repo pilot."""
import argparse
from collections import Counter
import io
import json
import keyword
from pathlib import Path
import random
import re
import tokenize

import mlx.core as mx
import numpy as np
from transformers import AutoTokenizer

from codebase_latent_transfer import COLORS, DEMO, Worker, build_code
from codebase_multiple_choice import multiple_choice, original_prompt
from codebase_transfer_diagnostics import QWEN, ROUTE_INSTRUCTION, capture, cases, projected, read_donor

ROOT = Path("work/codebase_python_calibration")
LEVELS = (32, 256)
IDENTIFIER_COUNT = 48
REPEATS = 3
CHUNK_SIZE = 256


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def load(path):
    return json.loads(path.read_text())


def prepare(root):
    t = AutoTokenizer.from_pretrained(QWEN / "0.8B")
    _, test, _ = cases()
    held_out = set(test[0]["names"]) | set(test[0]["modes"])
    held_ids = {v[0] for name in held_out for value in (name, " " + name)
                if len(v := t.encode(value, add_special_tokens=False)) == 1}
    forbidden = re.compile(r"\b(?:" + "|".join(sorted(held_out)) + r")\b")
    word_counts, token_counts = Counter(), Counter()
    chunks = []
    files = sorted((root / "corpus").rglob("*.py"))
    for path in files:
        with tokenize.open(path) as handle:
            code = handle.read()
        word_counts.update(tok.string for tok in tokenize.generate_tokens(io.StringIO(code).readline)
                           if tok.type == tokenize.NAME)
        token_counts.update(t.encode(code, add_special_tokens=False))
        ids = t.encode(forbidden.sub("placeholder", code), add_special_tokens=False)
        chunks.extend(ids[i:i + CHUNK_SIZE] for i in range(0, len(ids), CHUNK_SIZE))
    assert files
    ranked = [code for code, _ in token_counts.most_common()]
    selected = [code for code in ranked if code not in held_ids][:max(LEVELS)]
    remaining = dict.fromkeys(selected, REPEATS)
    task_windows = []
    possible = []
    for i, ids in enumerate(chunks):
        eligible = Counter(code for code in ids if code in remaining)
        if eligible:
            possible.append((i, eligible))
    while any(remaining.values()):
        index, score = max(possible, key=lambda item: sum(min(v, remaining[k])
                                                          for k, v in item[1].items()))
        assert any(remaining[k] and v for k, v in score.items())
        positions, chosen = [], []
        for pos, tid in enumerate(chunks[index]):
            if remaining.get(tid, 0):
                positions.append(pos)
                chosen.append(tid)
                remaining[tid] -= 1
        task_windows.append({"ids": chunks[index], "positions": positions, "selected_ids": chosen})
        possible.remove((index, score))

    def eligible(name):
        return (name.isascii() and name.isalpha() and name.islower() and len(name) >= 3
                and name not in held_out and name not in {"unknown", "run"}
                and name not in COLORS and not keyword.iskeyword(name)
                and len(t.encode(" " + name, add_special_tokens=False)) == 1)

    words = [name for name, _ in word_counts.most_common() if eligible(name)]
    common = words[:IDENTIFIER_COUNT]
    pool = [name for name in words[IDENTIFIER_COUNT:] if word_counts[name] >= 2]
    uncommon = random.Random(191).sample(pool, IDENTIFIER_COUNT)
    ordered_ranks = {tid: i + 1 for i, tid in enumerate(ranked)}
    data = {
        "sources": load(root / "corpus_provenance.json"), "file_count": len(files),
        "total_qwen_tokens": token_counts.total(), "raw_token_counts": [
            {"id": tid, "text": t.decode([tid]), "count": token_counts[tid]} for tid in selected],
        "held_out_identifier_ranks": {
            name: {text: ordered_ranks.get(v[0]) for text in (name, " " + name)
                   if len(v := t.encode(text, add_special_tokens=False)) == 1}
            for name in sorted(held_out)
        },
        "common": common, "uncommon": uncommon,
        "identifier_counts": {word: word_counts[word] for word in common + uncommon},
        "windows": task_windows,
    }
    save(root / "anchors.json", data)
    print(f"{len(files)} Python files, {token_counts.total()} Qwen tokens, {len(task_windows)} calibration windows",
          flush=True)


def contextual_repos(names, train):
    rows = []
    for i in range(0, len(names), 6):
        block = names[i:i+6]
        for row in train[:2]:
            rows.append({**row, "names": block})
    return rows


def capture_corpus(worker, root, key, anchors, train):
    token_rows = np.concatenate([worker.forward(item["ids"], carrier="slots", positions=item["positions"],
                                               capture=True) for item in anchors["windows"]], axis=0)
    banks = {"corpus": token_rows}
    for group in ("common", "uncommon"):
        banks[group] = capture(worker, contextual_repos(anchors[group], train), "short")
    if key == "target":
        _, test, familiar = cases()
        banks["test"] = capture(worker, train + test, "short")
        banks["familiar"] = capture(worker, familiar, "short")
    np.savez(root / f"{key}_states.npz", **banks)


def evaluate(worker, root, anchors, train, test):
    with np.load(root / "source_states.npz") as f:
        source = dict(f)
    with np.load(root / "target_states.npz") as f:
        target = dict(f)
    original = read_donor(QWEN)
    n = len(train)
    held = original["short"][n:]
    a, b = original["short"][:n], target["test"][:n]
    banks = {"blank": None, "original": projected(a, b, held),
             "familiar": projected(original["familiar"], target["familiar"], held)}
    position_ids = [tid for item in anchors["windows"] for tid in item["selected_ids"]]
    for size in LEVELS:
        top = {item["id"] for item in anchors["raw_token_counts"][:size]}
        mask = np.array([cid in top for cid in position_ids])
        s, t = source["corpus"][mask], target["corpus"][mask]
        assert len(s) == REPEATS * size
        bases = (a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]))
        banks[f"top_{size}_tokens_plus_original"] = projected(
            np.concatenate([s, bases[0]])[None], np.concatenate([t, bases[1]])[None], held)
        if size == max(LEVELS):
            banks[f"top_{size}_tokens_only"] = projected(s[None], t[None], held)
    for group in ("common", "uncommon"):
        banks[group + "_identifiers"] = projected(source[group], target[group], held)
    rows = []
    for i, row in enumerate(test):
        join = row["questions"][1]
        function = row["names"][join["file"]]
        mode = row["modes"][join["mode"]]
        scaffold = build_code(row, blank=True)
        questions = (
            ("route", f'Which function is stored in HANDLERS under the key "{mode}"?',
             row["names"], function, ROUTE_INSTRUCTION),
            ("value", f"What color does {function}() return?", COLORS, join["answer"], DEMO),
            ("join", join["text"], COLORS, join["answer"], DEMO),
        )
        for task_index, (task, question, options, expected, instruction) in enumerate(questions):
            order = list(options)
            random.Random(7193 + 97 * row["pair"] + task_index).shuffle(order)
            conditions = {}
            for label, patches in banks.items():
                patch = None if patches is None else patches[i]
                score = original_prompt(worker, scaffold, question, instruction, options, patch)
                record = {"original_prompt_constrained": score}
                if task != "value":
                    record["multiple_choice"] = [multiple_choice(worker, scaffold, question, order, patch)
                                                 for order in (order, order[::-1])]
                conditions[label] = record
            rows.append({"pair": row["pair"], "arm": row["arm"], "task": task, "question": question,
                         "expected": expected, "conditions": conditions})
        print(f"Scored case {i+1}/{len(test)}", flush=True)
    metadata = {key: value for key, value in anchors.items() if key != "windows"}
    save(Path("outputs/results_codebase_python_calibration.json"),
         {"corpus": metadata, "levels": LEVELS, "occurrences_per_token": REPEATS,
          "cases": rows, "peak_mlx_bytes": mx.get_peak_memory()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("prepare", "source", "target"), required=True)
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    root = args.checkpoint_dir
    if args.stage == "prepare":
        prepare(root)
    else:
        key = args.stage
        worker = Worker(QWEN, "0.8B" if key == "source" else "2B")
        anchors = load(root / "anchors.json")
        train, test, _ = cases()
        capture_corpus(worker, root, key, anchors, train)
        print(f"Captured {key} calibration states", flush=True)
        if key == "target":
            evaluate(worker, root, anchors, train, test)


if __name__ == "__main__":
    main()
