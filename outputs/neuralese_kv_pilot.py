"""Laptop replication of KV-conditioned retrieval and code synthesis."""
import argparse
import ast
import builtins
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import secrets
import subprocess
from typing import Optional

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import KVCache
import numpy as np
import pyarrow.parquet as pq

K = 64
MODELS = Path("work/codebase_transfer")
UPSTREAM = Path("work/neuralese-swarms")
REVISION = "66fbbd6e629ba5e341664d3b6f7a9a6f9a109590"
PYTHON = "/Library/Developer/CommandLineTools/usr/bin/python3"
PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(deny process-fork)
(deny file-read*)
(allow file-read* (subpath "/System") (subpath "/usr/lib")
 (subpath "/Library/Developer/CommandLineTools") (literal "/Library")
 (literal "/Library/Developer") (literal "/dev/null") (literal "/dev/urandom")
 (literal "/dev/random") (literal "/dev") (literal "/"))"""


def upstream_helpers():
    scope = {"ast": ast, "re": re, "Dict": dict, "List": list, "Optional": Optional,
             "Tuple": tuple, "builtins": builtins}
    for name, symbols in [
        ("run_kv_generative_eval", {"extract_sig_and_strip", "clean_generated_body"}),
        ("run_mbpp_stripped_swarm", {"BUILTIN_NAMES", "IdentifierStripper", "strip_identifiers"}),
    ]:
        path = UPSTREAM / "scripts" / (name + ".py")
        tree = ast.parse(path.read_text())
        selected = []
        for node in tree.body:
            if getattr(node, "name", None) in symbols or (
                isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in symbols
            ):
                selected.append(node)
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return scope


def synthetic_cases():
    pairs = [
        ("Return the number of characters in the input string after removing all spaces. For the empty string return {a}.",
         [("red blue", 7), (" b ", 1), ("x y z", 3)], ("", (7, 13))),
        ("Sum the positive integers in the input list. If there are no positive integers, return {a} instead.",
         [([2, -3, 4], 6), ([1, 3], 4), ([0, 5], 5)], ([-2, 0], (-7, -13))),
        ("Return the first item of the input list. For an empty list return the string '{a}'.",
         [(["ink", "pen"], "ink"), (["map"], "map"), (["box","lid"], "box")], ([], ("amber", "violet"))),
        ("Return the input string with its characters reversed. For the empty string return the string '{a}'.",
         [("lamp", "pmal"), ("paper", "repap"), ("fox", "xof")], ("", ("teal", "ivory"))),
        ("Return the maximum integer in the input list. For an empty list return {a}.",
         [([1, 5, 3], 5), ([-4, -1], -1), ([8], 8)], ([], (-11, -17))),
        ("Return the number of distinct items in the input list. For an empty list return {a}.",
         [([1, 1, 2], 2), ([3, 1, 2], 3), ([5, 5], 1)], ([], (19, 23))),
    ]
    rows = []
    for i, (text, normal, (edge_input, edge_answers)) in enumerate(pairs):
        core = [f"assert f0({x!r}) == {y!r}" for x, y in normal]
        for arm, answer in enumerate(edge_answers):
            rows.append({"id": f"pair{i}-{arm}", "spec": "# Task: " + text.format(a=answer),
                         "header": "def f0(v0):\n", "core": core,
                         "edge": [f"assert f0({edge_input!r}) == {answer!r}"], "imports": []})
    return rows


def datasets(root, helpers, *, generation_count=16):
    train = pq.read_table(root / "train.parquet").to_pylist()
    test = pq.read_table(root / "test.parquet").to_pylist()
    random.Random(42).shuffle(train)
    fit = [prefix for r in train[:96] for prefix in ("Code:\n" + r["code"], "Code:\n# Task: " + r["prompt"])]
    gen = []
    for r in test:
        tests = r["test_list"]
        stripped = helpers["extract_sig_and_strip"](r["code"], tests)
        if len(tests) >= 2 and stripped:
            _, header, tests = stripped
            gen.append({"id": r["task_id"], "header": header, "imports": r["test_imports"],
                        "spec": f"# Task: {r['prompt'].strip()}\n# Example: {tests[0].strip()}",
                        "core": tests[:1], "edge": tests[1:]})
    random.Random(42).shuffle(gen)
    # Match the upstream MBPP-8 candidate construction, including RNG use for MBPP-4.
    rng = random.Random(42)
    for n_files in (4, 8):
        order = list(range(len(test)))
        rng.shuffle(order)
        retrieval = []
        for i in order:
            distractors = rng.sample([j for j in range(len(test)) if j != i], n_files - 1)
            candidates = [i] + distractors
            rng.shuffle(candidates)
            retrieval.append({"candidate_ids": candidates, "gold": candidates.index(i),
                              "task_id": test[i]["task_id"], "query": test[i]["prompt"].strip()})
    retrieval = retrieval[:16]
    code_indices = sorted({i for row in retrieval for i in row["candidate_ids"]})
    docs = {i: "Code:\n" + helpers["strip_identifiers"](test[i]["code"].strip()) for i in code_indices}
    return fit, gen[:generation_count], synthetic_cases(), retrieval, docs


class Frozen:
    def __init__(self, name):
        self.model, self.tokenizer = load(str(MODELS / name))

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def capture(self, ids):
        cache = [KVCache() for _ in self.model.layers]
        # Intermediate cache tensors, each trimmed to the actual input length.
        self.model(mx.array([ids]), cache=cache)
        pairs = [layer.keys_and_values() for layer in cache]
        mx.eval(pairs)
        return cache

    def pack(self, cache, slots=K):
        length = cache[0].offset
        pooled = []
        for entry in cache:
            keys, values = entry.keys_and_values()
            unrotated = mx.fast.rope(keys, keys.shape[-1], traditional=False, base=1e6,
                                     scale=-1, offset=0)
            pair = mx.stack((unrotated, values), axis=0).astype(mx.float32)
            pooled.append(pair[:, 0].transpose(0, 2, 1, 3).reshape(2, length, -1))
        array = np.array(mx.stack(pooled))
        if slots == length:
            return array
        starts = np.arange(slots) * length // slots
        ends = ((np.arange(slots) + 1) * length + slots - 1) // slots
        cumsum = np.pad(array.cumsum(axis=2), ((0, 0), (0, 0), (1, 0), (0, 0)))
        return (cumsum[:, :, ends] - cumsum[:, :, starts]) / (ends - starts)[None, None, :, None]

    def inject(self, array):
        total = array.shape[2]
        cache = []
        for pair, block in zip(array, self.model.layers, strict=True):
            heads = block.self_attn.n_kv_heads
            keys, values = mx.array(pair, dtype=mx.float16).reshape(2, 1, total, heads, -1).transpose(0, 1, 3, 2, 4)
            keys = block.self_attn.rope(keys, offset=0)
            entry = KVCache()
            entry.state = keys, values, total
            cache.append(entry)
        return cache

    def get(self, text, *, slots=K):
        ids = self.ids(text)[:256]
        return self.pack(self.capture(ids), len(ids) if slots is None else slots).astype(np.float16)

    def nll(self, suffix_ids, cache):
        logits = self.model(mx.array([suffix_ids]), cache=cache)[0, 3:-1].astype(mx.float32)
        targets = mx.array(suffix_ids[4:])[:, None]
        nll = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, targets, axis=-1)[:, 0]
        return float(nll.mean())

    def generate(self, suffix_ids, cache):
        logits = self.model(mx.array([suffix_ids]), cache=cache)
        gen = []
        for step in range(128):
            next_token = mx.argmax(logits[0, -1])
            tid = int(next_token)
            if tid in self.tokenizer.eos_token_ids:
                break
            gen.append(tid)
            text = self.tokenizer.decode(gen)
            if step >= 7 and any(x in text for x in ("\n\ndef ", "\n\nassert ", "\n```", "\n# ")):
                break
            logits = self.model(next_token.reshape(1, 1), cache=cache)
        return self.tokenizer.decode(gen), len(gen)


def ridge_fit(source, target):
    maps = []
    for level in range(target.shape[1]):
        donor_level = round(level * (source.shape[1] - 1) / (target.shape[1] - 1))
        in_layer, out_layer = [], []
        for channel in range(2):
            x = source[:, donor_level, channel].reshape(-1, source.shape[-1]).astype(np.float32)
            y = target[:, level, channel].reshape(-1, target.shape[-1]).astype(np.float32)
            x_mean, y_mean = x.mean(0), y.mean(0)
            x -= x_mean
            y -= y_mean
            gram = x.T @ x
            ridge = 0.02 * np.trace(gram) / len(gram)
            matrix = np.linalg.solve(gram + ridge * np.eye(len(gram), dtype=np.float32), x.T @ y)
            in_layer.append(matrix)
            out_layer.append(y_mean - x_mean @ matrix)
        maps.append((donor_level, np.stack(in_layer), np.stack(out_layer)))
    return maps


def mapped(vector, maps):
    return np.stack([vector[level].astype(np.float32) @ weight + bias[:, None, :]
                     for level, weight, bias in maps]).astype(np.float16)


def pack_all(worker, texts):
    return np.stack([worker.get(t) for t in texts])


def read_donor(root, fit, specs, docs):
    worker = Frozen("0.5B")
    print("Capturing calibration texts", len(fit), flush=True)
    np.save(root / "source_fit.npy", pack_all(worker, fit))
    print("Capturing generation specs and retrieval files", len(specs), len(docs), flush=True)
    np.save(root / "source_specs.npy", pack_all(worker, specs))
    np.save(root / "source_docs.npy", pack_all(worker, list(docs.values())))


def check(code, tests, imports):
    if not tests:
        return True
    script = "import resource\nresource.setrlimit(resource.RLIMIT_CPU, (1, 1))\n"
    sentinel = secrets.token_hex(16)
    script += "\n".join([*imports, code, *tests, f"print({sentinel!r})"])
    try:
        result = subprocess.run(["/usr/bin/sandbox-exec", "-p", PROFILE, PYTHON, "-IB", "-c", script],
                                cwd="/", capture_output=True, timeout=2, env={"PATH": "/usr/bin:/bin"})
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0 and result.stdout.rstrip().endswith(sentinel.encode())


def receiver_cache(rows):
    return [KVCache() for _ in rows]


def target(root, helpers, fit, benchmark, synthetic, retrieval, docs):
    worker = Frozen("1.5B")
    print("Fitting layerwise KV maps", flush=True)
    source_fit = np.load(root / "source_fit.npy", mmap_mode="r")
    target_fit = pack_all(worker, fit)
    maps = ridge_fit(source_fit, target_fit)
    del target_fit, source_fit
    doc_vectors = {i: mapped(array, maps) for i, array in zip(docs, np.load(root / "source_docs.npy", mmap_mode="r"))}
    source_specs = np.load(root / "source_specs.npy", mmap_mode="r")
    print("Scoring retrieval", flush=True)
    retrieval_output = []
    rng = random.Random(1041)
    for row in retrieval:
        ids = worker.ids("\nTask description: " + row["query"])[:48]
        shuffled = row["candidate_ids"].copy()
        rng.shuffle(shuffled)
        conditions = {}
        for name in ["full_native", "native_64", "donor_64", "shuffled_64"]:
            losses = []
            for i in (shuffled if name == "shuffled_64" else row["candidate_ids"]):
                if name == "full_native":
                    cache = worker.capture(worker.ids(docs[i])[:256])
                elif name == "native_64":
                    cache = worker.inject(worker.get(docs[i]))
                else:
                    cache = worker.inject(doc_vectors[i])
                losses.append(worker.nll(ids, cache))
            conditions[name] = {"losses": losses, "prediction": int(np.argmin(losses))}
        retrieval_output.append({**row, "conditions": conditions, "shuffled_candidate_ids": shuffled})
    print("Generating code", flush=True)
    out = []
    for i, row in enumerate(benchmark + synthetic):
        is_synthetic = i >= len(benchmark)
        suffix = "\n" + row["header"]
        ids = worker.ids(suffix)
        prefix = worker.ids(row["spec"])
        full = worker.ids(row["spec"] + suffix)
        # Native prefix capture should reproduce the text baseline when the token boundary agrees.
        split_ok = prefix + ids == full
        other = (i ^ 1) if is_synthetic else (i + 1) % len(benchmark)
        cases = [
            ("text", full, lambda: receiver_cache(worker.model.layers)),
            ("no_spec", ids, lambda: receiver_cache(worker.model.layers)),
            ("native_64", ids, lambda: worker.inject(worker.get(row["spec"]))),
            ("donor_64", ids, lambda: worker.inject(mapped(source_specs[i], maps))),
            ("opposite_64" if is_synthetic else "shuffled_64", ids,
             lambda: worker.inject(mapped(source_specs[other], maps))),
        ]
        if split_ok:
            native = worker.capture(prefix)
            first = worker.model(mx.array([ids]), cache=worker.inject(worker.pack(native, len(prefix))))[0, -1]
            expected = worker.model(mx.array([full]), cache=receiver_cache(worker.model.layers))[0, -1]
            first, expected = first.astype(mx.float32), expected.astype(mx.float32)
            native_check = {"same_top_token": int(mx.argmax(first)) == int(mx.argmax(expected)),
                            "mean_absolute_logit_error": float(mx.abs(first - expected).mean())}
        else:
            native_check = None
        results = {}
        for name, prompt, cache in cases:
            raw, generated = worker.generate(prompt, cache())
            code = helpers["clean_generated_body"](row["header"], raw)
            core = check(code, row["core"], row["imports"])
            edge = check(code, row["edge"], row["imports"])
            results[name] = {"code": code, "generated_tokens": generated,
                             "core": core, "edge": edge,
                             "pass": core and edge and check(code, row["core"] + row["edge"], row["imports"])}
        out.append({**row, "suite": "counterfactual" if is_synthetic else "mbpp",
                    "native_cache_roundtrip": native_check, "conditions": results})
        print(row["id"], {k: (v["core"], v["pass"]) for k, v in results.items()}, flush=True)
    summary = {}
    for name in ("mbpp", "counterfactual"):
        rows = [r for r in out if r["suite"] == name]
        summary[name] = {k: {metric: sum(r["conditions"][k][metric] for r in rows)
                            for metric in ("core", "edge", "pass")} for k in rows[0]["conditions"]}
    summary["retrieval"] = dict(Counter(k for r in retrieval_output for k, value in r["conditions"].items()
                                        if value["prediction"] == r["gold"]))
    for name in retrieval_output[0]["conditions"]:
        summary["retrieval"].setdefault(name, 0)
    result = {
        "reference_commit": REVISION, "slots": K, "calibration_texts": len(fit),
        "models": ["Qwen2.5-Coder-0.5B-Instruct 4-bit MLX", "Qwen2.5-Coder-1.5B-Instruct 4-bit MLX"],
        "model_revisions": ["6b16732e5af5cd9bd600186ad59fa618867ef7a4", "b3252a2f97102b1fb1571fec2c9b27219a8536be"],
        "dataset_revision": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        "dataset_sha256": {s: hashlib.sha256((root / f"{s}.parquet").read_bytes()).hexdigest()
                           for s in ("train", "test")},
        "summary": summary, "generation": out, "retrieval": retrieval_output,
        "donor_message_bytes": int(source_specs[0].nbytes),
        "recipient_cache_bytes": int(mapped(source_specs[0], maps).nbytes),
    }
    Path("outputs/results_neuralese_kv_pilot.json").write_text(json.dumps(result, indent=2) + "\n")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("source", "target"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("work/neuralese_kv"))
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    helpers = upstream_helpers()
    fit, benchmark, synthetic, retrieval, docs = datasets(args.checkpoint_dir, helpers)
    if args.stage == "source":
        specs = ["Code:\n" + row["spec"] for row in benchmark + synthetic]
        read_donor(args.checkpoint_dir, fit, specs, docs)
    else:
        target(args.checkpoint_dir, helpers, fit, benchmark, synthetic, retrieval, docs)


if __name__ == "__main__":
    main()
