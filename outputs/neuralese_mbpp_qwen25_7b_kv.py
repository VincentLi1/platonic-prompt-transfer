"""Test pooled and unpooled 0.5B donor caches in the Qwen2.5-Coder-7B recipient."""
import argparse
import hashlib
from itertools import islice
import json
import os
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import KVCache
from mlx_lm.sample_utils import make_sampler
import numpy as np

from codebase_latent_transfer import Worker as SlotWorker, build_code, dataset, fit_map
from neuralese_kv_pilot import datasets, mapped, ridge_fit, upstream_helpers
from neuralese_mbpp_examples import SCALE, prompt
from neuralese_mbpp_examples64 import OUTPUT as SMALL_KV_RESULT, with_demos
from neuralese_mbpp_qwen25_7b import Coder7B, GREEDY, MODEL, greedy_batch, revision
from neuralese_mbpp_scale import score

RESULT = Path("outputs/results_neuralese_mbpp_qwen25_7b_kv.json")
RESULT64 = Path("outputs/results_neuralese_mbpp_qwen25_7b_kv64.json")
SAMPLE_RESULT = Path("outputs/results_neuralese_mbpp_qwen25_7b_kv_pass3.json")
SAMPLE_RESULT64 = Path("outputs/results_neuralese_mbpp_qwen25_7b_kv64_pass3.json")
SLOT_RESULT = Path("outputs/results_codebase_latent_transfer_qwen25_7b.json")
COUNT = 16


def capture(root, fit):
    worker = Coder7B()
    lengths = json.loads((root / "examples64_fit_source_lengths.json").read_text())
    layers = len(worker.model.layers)
    attn = worker.model.layers[0].self_attn
    width = attn.n_kv_heads * (worker.model.args.hidden_size // attn.n_heads)
    raw = np.lib.format.open_memmap(root / "kv7_fit_raw.npy", mode="w+", dtype=np.float16,
                                    shape=(layers, 2, sum(lengths), width))
    pooled = np.lib.format.open_memmap(root / "kv7_fit_pooled.npy", mode="w+", dtype=np.float16,
                                       shape=(len(fit), layers, 2, 64, width))
    hashes = hashlib.sha256()
    offset = 0
    for i, text in enumerate(fit):
        ids = worker.ids(text)
        assert len(ids) == lengths[i], i
        hashes.update(np.asarray(ids + [-1], dtype="<i4").tobytes())
        cache = worker.capture(ids)
        raw[:, :, offset:offset+len(ids)] = worker.pack(cache, len(ids))
        if len(ids) > 256:
            cache = worker.capture(ids[:256])
        pooled[i] = worker.pack(cache)
        offset += len(ids)
        if (i+1) % 24 == 0:
            raw.flush()
            pooled.flush()
            mx.clear_cache()
            print("Captured calibration documents", i+1, flush=True)
    assert hashes.hexdigest() == (root / "examples64_fit_source_token_hash.txt").read_text().strip()


def fit_maps(root):
    jobs = [
        ("pooled", "source_fit.npy", "kv7_fit_pooled.npy"),
        ("raw", "examples64_fit_source_raw.npy", "kv7_fit_raw.npy"),
    ]
    for name, source_file, target_file in jobs:
        source = np.load(root / source_file, mmap_mode="r")
        target = np.load(root / target_file, mmap_mode="r")
        if name == "raw":
            source, target = source[None], target[None]
        maps = ridge_fit(source, target)
        depths, matrices, means = zip(*maps, strict=True)
        np.savez(root / f"kv7_map_{name}.npz", indices=depths,
                 matrices=np.stack(matrices), means=np.stack(means))
        print("Fitted", name, flush=True)


def load_maps(root):
    maps = {}
    for name in ("pooled", "raw"):
        with np.load(root / f"kv7_map_{name}.npz") as data:
            maps[name] = list(zip(data["indices"], data["matrices"], data["means"], strict=True))
    return maps


def contexts(worker, root, rows):
    pooled = np.load(root / "examples64_5.npy", mmap_mode="r")
    raw = np.load(root / "examples64_eval_source_raw.npy", mmap_mode="r")
    lengths = json.loads((root / "examples64_eval_source_lengths.json").read_text())
    offsets = np.cumsum([0] + lengths)
    maps = load_maps(root)
    for i, row in enumerate(rows):
        prompt_ids = worker.ids(prompt(row, 5))
        header = worker.ids("\n" + row["header"])
        donor = raw[:, :, offsets[i]:offsets[i+1]]
        wrong = (i+1) % len(pooled)
        # These fixtures contain recipient-owned text only in the native branches.
        yield row, header, prompt_ids, {
            "donor_64": mapped(pooled[i], maps["pooled"]),
            "donor_raw": mapped(donor, maps["raw"]),
            "donor_raw_pooled_fit": mapped(donor, maps["pooled"]),
            "wrong_donor_64": mapped(pooled[wrong], maps["pooled"]),
        }


def evaluate(root, rows, helpers):
    worker = Coder7B()
    baseline = {row["id"]: row for row in json.loads(GREEDY.read_text())["cases"]}
    small = {row["id"]: row["conditions"] for row in json.loads(SMALL_KV_RESULT.read_text())["cases"]}
    snapshot = root / "kv7_eval_progress.json"
    completed = json.loads(snapshot.read_text()) if snapshot.exists() else []
    output = list(completed)
    for i, (row, header, prompt_ids, vectors) in enumerate(contexts(worker, root, rows)):
        if i < len(completed):
            assert completed[i]["id"] == row["id"]
            continue
        exact = worker.capture(prompt_ids)
        native_64 = worker.pack(exact).astype(np.float16)
        caches = {"native_exact": exact, "native_64": worker.inject(native_64)}
        caches.update({name: worker.inject(vector) for name, vector in vectors.items()})
        decoded = []
        for offset in range(0, len(caches), 3):
            group = list(caches.values())[offset:offset+3]
            decoded.extend(greedy_batch(worker, [header] * len(group), caches=group))
            mx.clear_cache()
        results = {"full_text": baseline[row["id"]]}
        for name, text in zip(caches, decoded, strict=True):
            results[name] = score(helpers["clean_generated_body"](row["header"], text), row)
        old = small[row["id"]]
        output.append({"id": row["id"], "conditions": results, "small_model_pass": {
            "full_text": old["text_5"]["pass"], "native_exact": old["exact_native_5"]["pass"],
            "native_64": old["native_64_5"]["pass"], "donor_64": old["mapped_64_5"]["pass"],
            "donor_raw": old["cross_unpooled_5"]["pass"],
            "donor_raw_pooled_fit": old["cross_unpooled_pooled_fit_5"]["pass"],
        }})
        print(i+1, row["id"], {name: result["pass"] for name, result in results.items()}, flush=True)
        snapshot.write_text(json.dumps(output, indent=2) + "\n")
    summary = {name: sum(r["conditions"][name]["pass"] for r in output) for name in output[0]["conditions"]}
    RESULT.write_text(json.dumps({"recipient_revision": revision(), "summary": summary, "cases": output},
                                 indent=2) + "\n")
    print(summary, flush=True)


def evaluate64(root, rows, helpers):
    worker = Coder7B()
    baseline = {row["id"]: row for row in json.loads(GREEDY.read_text())["cases"]}
    small = {row["id"]: row["conditions"] for row in json.loads(SMALL_KV_RESULT.read_text())["cases"]}
    snapshot = root / "kv7_eval64_progress.json"
    if snapshot.exists():
        completed = json.loads(snapshot.read_text())
    else:
        completed = json.loads(RESULT.read_text())["cases"] if RESULT.exists() else []
    assert [r["id"] for r in completed] == [r["id"] for r in rows[:len(completed)]]
    entries = islice(contexts(worker, root, rows), len(completed), None)
    group_size = int(os.environ.get("MBPP_KV_CASE_BATCH", "2"))
    decode_batch = int(os.environ.get("MBPP_KV_DECODE_BATCH", "4"))
    while group := list(islice(entries, group_size)):
        heads, caches, metadata = [], [], []
        for row, header, prompt_ids, vectors in group:
            exact = worker.capture(prompt_ids)
            cases = {"native_exact": exact, "native_64": worker.inject(worker.pack(exact).astype(np.float16))}
            cases.update({name: worker.inject(vector) for name, vector in vectors.items()})
            heads.extend([header] * len(cases))
            caches.extend(cases.values())
            metadata.extend((row, name) for name in cases)
        decoded = []
        for start in range(0, len(heads), decode_batch):
            decoded.extend(greedy_batch(worker, heads[start:start+decode_batch],
                                        caches=caches[start:start+decode_batch],
                                        completion_batch_size=decode_batch))
            mx.clear_cache()
        outcomes = {row["id"]: {"full_text": baseline[row["id"]]} for row, *_ in group}
        for (row, name), text in zip(metadata, decoded, strict=True):
            code = helpers["clean_generated_body"](row["header"], text)
            outcomes[row["id"]][name] = score(code, row)
        for row, *_ in group:
            task = row["id"]
            old = small[task]
            completed.append({"id": task, "conditions": outcomes[task], "small_model_pass": {
                "full_text": old["text_5"]["pass"], "native_exact": old["exact_native_5"]["pass"],
                "native_64": old["native_64_5"]["pass"], "donor_64": old["mapped_64_5"]["pass"],
                "donor_raw": old["cross_unpooled_5"]["pass"],
                "donor_raw_pooled_fit": old["cross_unpooled_pooled_fit_5"]["pass"],
            }})
            print(len(completed), task, {k: v["pass"] for k,v in outcomes[task].items()}, flush=True)
        temporary = snapshot.with_suffix(".tmp")
        temporary.write_text(json.dumps(completed, indent=2) + "\n")
        temporary.replace(snapshot)
        mx.clear_cache()
    summary = {name: sum(r["conditions"][name]["pass"] for r in completed)
               for name in completed[0]["conditions"]}
    RESULT64.write_text(json.dumps({"recipient_revision": revision(), "summary": summary,
                                    "cases": completed}, indent=2) + "\n")
    print(summary, flush=True)


def clone(cache):
    out = []
    for entry in cache:
        keys, values = entry.keys_and_values()
        new = KVCache()
        new.state = keys, values, entry.offset
        out.append(new)
    return out


def sample(root, rows, helpers, *, pilot=False):
    worker = Coder7B()
    sampler = make_sampler(temp=0.7, top_k=40)
    greedy_result = RESULT if pilot else RESULT64
    greedy = {r["id"]: r["conditions"] for r in json.loads(greedy_result.read_text())["cases"]}
    snapshot = root / ("kv7_sample_progress.json" if pilot else "kv7_sample64_progress.json")
    output = json.loads(snapshot.read_text()) if snapshot.exists() else []
    for i, (row, header, prompt_ids, vectors) in enumerate(contexts(worker, root, rows)):
        if i < len(output):
            assert output[i]["id"] == row["id"]
            continue
        exact = worker.capture(prompt_ids)
        caches = {"native_exact": exact, "native_64": worker.inject(worker.pack(exact).astype(np.float16)),
                  "donor_64": worker.inject(vectors["donor_64"]),
                  "donor_raw_pooled_fit": worker.inject(vectors["donor_raw_pooled_fit"])}
        mx.random.seed(64275 + row["id"])
        prompts = [clone(cache) for cache in caches.values() for _ in range(3)]
        raw = greedy_batch(worker, [header] * len(prompts), caches=prompts, sampler=sampler)
        conditions = {}
        for n, name in enumerate(caches):
            trials = [score(helpers["clean_generated_body"](row["header"], text), row)
                      for text in raw[3*n:3*n+3]]
            conditions[name] = {"samples": trials, "greedy": greedy[row["id"]][name]["pass"]}
        mx.clear_cache()
        output.append({"id": row["id"], "conditions": conditions})
        print(i+1, row["id"], {name: sum(x["pass"] for x in result["samples"])
                               for name, result in conditions.items()}, flush=True)
        snapshot.write_text(json.dumps(output, indent=2) + "\n")
    summary = {}
    for name in output[0]["conditions"]:
        counts = [sum(x["pass"] for x in r["conditions"][name]["samples"]) for r in output]
        summary[name] = {"pass_at_1": sum(counts) / (3*len(rows)),
                         "pass_at_3": sum(c > 0 for c in counts) / len(rows),
                         "greedy": sum(r["conditions"][name]["greedy"] for r in output)}
    result = SAMPLE_RESULT if pilot else SAMPLE_RESULT64
    result.write_text(json.dumps({"summary": summary, "cases": output}, indent=2) + "\n")
    print(summary, flush=True)


def named_slots():
    worker = SlotWorker(MODEL.parent, MODEL.name, lazy=True)
    rows = list(dataset())
    train = sum(row["train"] for row in rows)
    donor = np.load("work/codebase_transfer/donor_keys.npz")["short_slots"]
    native = np.stack([worker.capture(row, "short", "slots") for row in rows])
    a, b = [array[:train].reshape(-1, array.shape[-1]) for array in (donor, native)]
    donor_mean, target_mean = a.mean(0), b.mean(0)
    matrices = {
        name: fit_map(a - donor_mean, b - target_mean, shuff=shuffled)
        for name, shuffled in (("mapped", False), ("shuffled", True))
    }
    aligned = {name: (donor - donor_mean) @ matrix + target_mean for name, matrix in matrices.items()}
    output = []
    for i, row in enumerate(rows[train:], train):
        blank = build_code(row, blank=True)
        for q in row["questions"]:
            question = q["text"]
            predictions = {
                "full": worker.score(build_code(row), question),
                "retrieved": worker.score(build_code(row, excerpt=q), question),
                "blank": worker.score(blank, question),
            }
            patches = {"native": native[i], "mapped": aligned["mapped"][i],
                       "opposite": aligned["mapped"][i ^ 1], "shuffled": aligned["shuffled"][i]}
            for name, patch in patches.items():
                predictions[name] = worker.score(blank, question, carrier="slots", patch=patch)
            output.append({"pair": row["pair"], "arm": row["arm"], "question": q,
                           "conditions": predictions})
            print(row["pair"], row["arm"], q["kind"], {k: v["greedy"] for k,v in predictions.items()},
                  flush=True)
        mx.clear_cache()
    summary = {
        kind: {name: sum(r["conditions"][name]["greedy"] == r["question"]["answer"]
                         for r in output if r["question"]["kind"] == kind)
               for name in output[0]["conditions"]}
        for kind in ("direct", "join")
    }
    SLOT_RESULT.write_text(json.dumps({"summary": summary, "cases": output}, indent=2) + "\n")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("capture", "fit", "evaluate", "evaluate64", "evaluate16",
                                            "sample", "sample_pilot", "named_slots"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.checkpoint_dir
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(4250 * 1024**2)
    helpers = upstream_helpers()
    if args.stage == "capture":
        fit, *_ = datasets(root, helpers)
        capture(root, fit)
    elif args.stage == "fit":
        fit_maps(root)
    elif args.stage == "named_slots":
        named_slots()
    else:
        count = {"sample_pilot": 8, "evaluate16": COUNT}.get(args.stage, 64)
        rows = with_demos(root, json.loads(SCALE.read_text())["cases"][:count])
        if args.stage.startswith("sample"):
            sample(root, rows, helpers, pilot=args.stage == "sample_pilot")
        elif args.stage == "evaluate16":
            evaluate(root, rows, helpers)
        else:
            evaluate64(root, rows, helpers)


if __name__ == "__main__":
    main()
