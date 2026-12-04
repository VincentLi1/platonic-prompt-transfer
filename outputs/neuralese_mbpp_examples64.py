"""Run the demo-count sweep on 64 tasks and test native-length cross-model KV."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import re
import string
import subprocess

import mlx.core as mx
from mlx_lm.models.cache import KVCache
import numpy as np
import pyarrow.parquet as pq

from neuralese_kv_pilot import (
    Frozen, PROFILE, PYTHON, datasets, mapped, ridge_fit, upstream_helpers,
)
from neuralese_mbpp_examples import COUNTS, SCALE, demonstrations, prompt
from neuralese_mbpp_scale import score

ORIGINAL = Path("outputs/results_neuralese_mbpp_examples.json")
OUTPUT = Path("outputs/results_neuralese_mbpp_examples64.json")
STOP = ("\n\ndef ", "\n\nassert ", "\n```", "\n# ")


def input_tuple(assertion):
    calls = ast.walk(ast.parse(assertion))
    call = next(n for n in calls if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == "f0")
    return tuple(ast.literal_eval(a) for a in call.args)


def change(value, rng):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        delta = rng.randint(1, 7)
        return value + delta if value >= 0 else value - delta
    if isinstance(value, float):
        return value + rng.randint(1, 7) / 3
    if isinstance(value, str):
        if not value:
            return value
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value) and (
            len(value) <= 2 or not set(value) <= {"0", "1"}
        ):
            number = float(value) if "." in value else int(value)
            return str(change(number, rng))
        alphabet = "01" if set(value) <= {"0", "1"} else string.ascii_lowercase + string.ascii_uppercase
        letters = [i for i, c in enumerate(value) if c in alphabet]
        if not letters:
            return value
        pos = rng.choice(letters)
        ch = value[pos]
        options = "01" if alphabet == "01" else string.ascii_uppercase if ch.isupper() else string.ascii_lowercase
        return value[:pos] + rng.choice(options.replace(ch, "")) + value[pos+1:]
    if isinstance(value, (list, tuple)) and value:
        items = list(value)
        pos = rng.randrange(len(items))
        items[pos] = change(items[pos], rng)
        return type(value)(items)
    return value


def examples_for(row, reference, helpers):
    inputs = [input_tuple(test) for test in row["core"] + row["edge"]]
    seed = inputs[0]
    rng = random.Random(98150 + row["id"])
    candidates = []
    for i in range(120):
        values = list(seed)
        # Vary the primary data argument first, retaining indexes and other parameters.
        focus = rng.randrange(len(seed)) if i % 5 == 0 else 0
        for _ in range(1 if i % 3 == 0 else 1 + rng.randrange(4)):
            values[focus] = change(values[focus], rng)
        args = tuple(values)
        if row["id"] == 455 and args[0] not in range(1, 13):
            continue
        if args not in inputs and args not in candidates:
            candidates.append(args)
    # Derive outputs from the released reference in an isolated process.
    orig, _, _ = helpers["extract_sig_and_strip"](reference["code"], reference["test_list"])
    harness = f"""
import math
import resource
resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
{reference['code']}
for args in {candidates!r}:
    try:
        out = {orig}(*args)
        print("MBPP_DEMO", repr(out), repr(args), sep="\\t")
    except Exception:
        pass
"""
    result = subprocess.run(
        ["/usr/bin/sandbox-exec", "-p", PROFILE, PYTHON, "-IB", "-c", harness],
        capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, cwd="/", timeout=3,
    )
    if result.returncode:
        raise RuntimeError(f"Reference process failed on task {row['id']}: {result.stderr[:400]}")
    examples = []
    for line in result.stdout.splitlines():
        if not line.startswith("MBPP_DEMO\t"):
            continue
        _, answer, args = line.split("\t", 2)
        try:
            args, expected = ast.literal_eval(args), ast.literal_eval(answer)
            json.dumps({"args": args, "expected": expected}, allow_nan=False)
        except (SyntaxError, ValueError, TypeError):
            continue
        # Preserve literals with meaningful Python container types for prompt construction.
        examples.append({"args": args, "expected": expected})
    if len(examples) < 5:
        raise ValueError(f"Task {row['id']} has only {len(examples)} fresh examples")
    return examples[:5]


def prepare(root, rows, helpers):
    prior = demonstrations()
    reference = {r["task_id"]: r for r in pq.read_table(root / "test.parquet").to_pylist()}
    lines = []
    for row in rows:
        task = row["id"]
        examples = prior[task] if task in prior else examples_for(row, reference[task], helpers)
        held_out = [input_tuple(test) for test in row["core"] + row["edge"]]
        assert all(tuple(ex["args"]) not in held_out for ex in examples), task
        assert len({repr(ex["args"]) for ex in examples}) == 5, task
        lines.append({"id": task, "literals": [[repr(tuple(d["args"])), repr(d["expected"])] for d in examples]})
    (root / "examples64_inputs.json").write_text(json.dumps(lines, indent=2) + "\n")
    print(f"Prepared 5 disjoint demonstrations for all {len(rows)} tasks", flush=True)


def with_demos(root, rows):
    saved = {r["id"]: r for r in json.loads((root / "examples64_inputs.json").read_text())}
    return [{**row, "demonstrations": [
        {"args": ast.literal_eval(args), "expected": ast.literal_eval(value)}
        for args, value in saved[row["id"]]["literals"]
    ]} for row in rows]


def raw_pack(worker, texts, root, name):
    arrays = []
    lengths = []
    tokens = hashlib.sha256()
    for text in texts:
        ids = worker.ids(text)
        lengths.append(len(ids))
        tokens.update(np.asarray(ids + [-1], dtype="<i4").tobytes())
        arrays.append(worker.pack(worker.capture(ids), len(ids)).astype(np.float16))
    np.save(root / f"{name}_raw.npy", np.concatenate(arrays, axis=2))
    del arrays
    (root / f"{name}_lengths.json").write_text(json.dumps(lengths) + "\n")
    (root / f"{name}_token_hash.txt").write_text(tokens.hexdigest() + "\n")


def source(root, rows, fit):
    worker = Frozen("0.5B")
    for count in COUNTS:
        pool = []
        for row in rows:
            ids = worker.ids(prompt(row, count, donor=True))
            pool.append(worker.pack(worker.capture(ids)).astype(np.float16))
        np.save(root / f"examples64_{count}.npy", np.stack(pool))
    raw_pack(worker, fit, root, "examples64_fit_source")
    raw_pack(worker, [prompt(row, 5, donor=True) for row in rows], root, "examples64_eval_source")


def combine_caches(caches):
    combined = []
    for group in zip(*caches, strict=True):
        cache = KVCache()
        keys, values, offset = zip(*(entry.state for entry in group), strict=True)
        assert len(set(offset)) == 1
        cache.state = mx.concatenate(keys, axis=0), mx.concatenate(values, axis=0), offset[0]
        combined.append(cache)
    return combined


def batch_generate(worker, ids, vectors):
    cache = combine_caches([worker.inject(vector) for vector in vectors])
    logits = worker.model(mx.array([ids] * len(vectors)), cache=cache)
    tokens = [[] for _ in vectors]
    finished = [False] * len(tokens)
    for step in range(128):
        ids_next = mx.argmax(logits[:, -1], axis=-1)
        for i, token in enumerate(ids_next.tolist()):
            if finished[i]:
                continue
            if token in worker.tokenizer.eos_token_ids:
                finished[i] = True
                continue
            tokens[i].append(token)
            if step >= 7:
                text = worker.tokenizer.decode(tokens[i])
                if any(s in text for s in STOP):
                    finished[i] = True
        if all(finished):
            break
        logits = worker.model(ids_next[:, None], cache=cache)
    return [worker.tokenizer.decode(output) for output in tokens]


def target(root, rows, fit, helpers):
    worker = Frozen("1.5B")
    saved = {r["id"]: r for r in json.loads(ORIGINAL.read_text())["cases"]}
    # Sample a disjoint fixed replacement within the enlarged set. The 16 overlapping
    # cases retain the original wrong-donor control and identical predictions.
    previous_order = list(saved)
    dataset_ids = [r["id"] for r in rows]
    evaluated = {}
    snapshot = root / "examples64_progress.json"
    if snapshot.exists():
        evaluated = {r["id"]: r for r in json.loads(snapshot.read_text())}
    print("Fitting pooled and native-length bridges", flush=True)
    raw_target, pooled_target, lengths = [], [], []
    tokens = hashlib.sha256()
    for text in fit:
        ids = worker.ids(text)
        cache = worker.capture(ids)
        lengths.append(len(ids))
        tokens.update(np.asarray(ids + [-1], dtype="<i4").tobytes())
        raw_target.append(worker.pack(cache, len(ids)).astype(np.float16))
        pooled_cache = worker.capture(ids[:256]) if len(ids) > 256 else cache
        pooled_target.append(worker.pack(pooled_cache).astype(np.float16))
    donor_lengths = json.loads((root / "examples64_fit_source_lengths.json").read_text())
    assert donor_lengths == lengths, "Calibration token positions differ between models"
    assert tokens.hexdigest() == (root / "examples64_fit_source_token_hash.txt").read_text().strip()
    raw_source = np.load(root / "examples64_fit_source_raw.npy", mmap_mode="r")
    raw_maps = ridge_fit(raw_source[None], np.concatenate(raw_target, axis=2)[None])
    del raw_target, raw_source
    pooled_maps = ridge_fit(np.load(root / "source_fit.npy", mmap_mode="r"), np.stack(pooled_target))
    del pooled_target
    arrays = {n: np.load(root / f"examples64_{n}.npy", mmap_mode="r") for n in COUNTS}
    raw_eval = np.load(root / "examples64_eval_source_raw.npy", mmap_mode="r")
    raw_lengths = json.loads((root / "examples64_eval_source_lengths.json").read_text())
    positions = np.cumsum([0] + raw_lengths)
    output = []
    def assess(text, row):
        return score(helpers["clean_generated_body"](row["header"], text), row)

    for i, row in enumerate(rows):
        task = row["id"]
        if task in evaluated:
            output.append(evaluated[task])
            continue
        header = worker.ids("\n" + row["header"])
        if task in saved:
            results = dict(saved[task]["conditions"])
            wrong = previous_order[(previous_order.index(task)+1) % len(previous_order)]
        else:
            results = {"mapped_0": row["conditions"]["donor_description"]}
            variants = {}
            for count in COUNTS:
                prefix = worker.ids(prompt(row, count))
                prefix_cache = worker.capture(prefix)
                variants[f"native_64_{count}"] = worker.pack(prefix_cache).astype(np.float16)
                variants[f"mapped_64_{count}"] = mapped(arrays[count][i], pooled_maps)
                # Using the same exact cache to decode verifies the full-text path
                # once per task at five demonstrations.
                exact, _ = worker.generate(header, prefix_cache)
                results[f"exact_native_{count}"] = assess(exact, row)
                if count == 5:
                    text, _ = worker.generate(prefix + header, [KVCache() for _ in worker.model.layers])
                    results["text_5"] = assess(text, row)
                else:
                    results[f"text_{count}"] = results.pop(f"exact_native_{count}")
            wrong = dataset_ids[(i+1) % len(rows)]
            variants["opposite_5"] = mapped(arrays[5][(i+1) % len(rows)], pooled_maps)
            decoded = batch_generate(worker, header, list(variants.values()))
            for name, text in zip(variants, decoded, strict=True):
                results[name] = assess(text, row)
        raw = raw_eval[:, :, positions[i]:positions[i+1]]
        for name, bridge in (("cross_unpooled_5", raw_maps),
                             ("cross_unpooled_pooled_fit_5", pooled_maps)):
            translated = mapped(raw, bridge)
            text, _ = worker.generate(header, worker.inject(translated))
            results[name] = assess(text, row)
        item = {**{k: row[k] for k in ("id", "spec", "header", "core", "edge", "imports")},
                "demonstrations": [f"f0{tuple(d['args'])!r} == {d['expected']!r}" for d in row["demonstrations"]],
                "donor_tokens_5": raw_lengths[i], "wrong_donor_id": wrong, "conditions": results}
        output.append(item)
        print(i+1, task, {k: v["pass"] for k,v in results.items()}, flush=True)
        if len(output) % 4 == 0:
            snapshot.write_text(json.dumps(output, indent=2) + "\n")
    summary = {name: {metric: sum(r["conditions"][name][metric] for r in output)
                      for metric in ("seen", "all_held_out", "pass")}
               for name in output[0]["conditions"]}
    OUTPUT.write_text(json.dumps({"summary": summary, "cases": output}, indent=2) + "\n")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "source", "target"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.checkpoint_dir
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    rows = json.loads(SCALE.read_text())["cases"]
    helpers = upstream_helpers()
    if args.stage == "prepare":
        prepare(root, rows, helpers)
    else:
        fit, *_ = datasets(root, helpers)
        rows = with_demos(root, rows)
        if args.stage == "source":
            source(root, rows, fit)
        else:
            target(root, rows, fit, helpers)


if __name__ == "__main__":
    main()
