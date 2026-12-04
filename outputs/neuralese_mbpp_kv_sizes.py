"""Compare exact and pooled native and mapped caches on the fixed 64-task MBPP set."""
import argparse
from itertools import islice
import json
import mmap
import os
from pathlib import Path
from statistics import median

import mlx.core as mx
from mlx_lm import load
import numpy as np

from neuralese_kv_pilot import Frozen, datasets, mapped, ridge_fit, upstream_helpers
from neuralese_mbpp_examples import SCALE, prompt
from neuralese_mbpp_examples64 import OUTPUT as KV15, with_demos
from neuralese_mbpp_qwen25_7b import greedy_batch
from neuralese_mbpp_qwen25_7b_kv import RESULT64 as KV7
from neuralese_mbpp_scale import score

SLOTS = (32, 64, 128)
MODELS = {
    "coder15": ("Qwen2.5-Coder-1.5B-Instruct", Path("work/codebase_transfer/1.5B"), 4),
    "coder3": ("Qwen2.5-Coder-3B-Instruct", Path("work/qwen25_coder_3b_4bit"), 4),
    "qwen34": ("Qwen3-4B-Instruct-2507", Path("work/qwen3_4b_2507_4bit"), 4),
    "coder7": ("Qwen2.5-Coder-7B-Instruct", Path("work/qwen25_coder_7b_3bit"), 3),
}


class Worker(Frozen):
    def __init__(self, path):
        self.model, self.tokenizer = load(str(path), lazy=True)
        self.attention = self.model.layers[0].self_attn
        self.heads = self.attention.n_kv_heads
        self.head_dim = getattr(self.model.args, "head_dim", None) or (
            self.model.args.hidden_size // self.attention.n_heads
        )
        self.width = self.heads * self.head_dim
        self.theta = self.model.args.rope_theta
        self.layers = len(self.model.layers)
        self.traditional = getattr(self.model.args, "rope_traditional", False)
        # This inverse implements regular RoPE. The measured checkpoints use either
        # an unscaled RoPE config or the equivalent default rope type.
        scaling = self.model.args.rope_scaling or {}
        if scaling.get("rope_type", scaling.get("type", "default")) != "default":
            raise ValueError(f"Unrotation requires regular RoPE: {scaling}")

    def unrotate(self, cache):
        length = cache[0].offset
        arrays = []
        for entry in cache:
            keys, values = entry.keys_and_values()
            keys = mx.fast.rope(keys, self.head_dim, traditional=self.traditional,
                                base=self.theta, scale=-1, offset=0)
            pair = mx.stack((keys, values), axis=0)[:, 0]
            arrays.append(pair.transpose(0, 2, 1, 3).reshape(2, length, self.width))
        return np.asarray(mx.stack(arrays).astype(mx.float32))

    def slot_bytes(self):
        return self.layers * self.width * 2 * 2


def pool(array, count):
    length = array.shape[2]
    if length == count:
        return array.astype(np.float16)
    starts = np.arange(count) * length // count
    ends = ((np.arange(count) + 1) * length + count - 1) // count
    prefix = np.pad(array.cumsum(axis=2, dtype=np.float32), ((0, 0), (0, 0), (1, 0), (0, 0)))
    return ((prefix[:, :, ends] - prefix[:, :, starts]) / (ends-starts)[None, None, :, None]).astype(np.float16)


def target_file(root, model):
    return root / f"kv_sweep_{model}_calibration.npy"


def map_file(root, model):
    return root / ("kv7_map_pooled.npz" if model == "coder7" else f"kv_sweep_{model}_map.npz")


def load_maps(root, model):
    with np.load(map_file(root, model)) as data:
        return list(zip(data["indices"], data["matrices"], data["means"], strict=True))


def result_file(model):
    return Path("outputs") / f"results_neuralese_mbpp_kv_sizes_{model}.json"


def capture(root, model, fit):
    _, path, _ = MODELS[model]
    worker = Worker(path)
    # Layer-major layout lets the CPU fit read a single contiguous layer at a time.
    captures = np.lib.format.open_memmap(target_file(root, model), mode="w+", dtype=np.float16,
                                         shape=(worker.layers, 2, len(fit), 64, worker.width))
    for i, text in enumerate(fit):
        cache = worker.capture(worker.ids(text)[:256])
        captures[:, :, i] = pool(worker.unrotate(cache), 64)
        if (i+1) % 24 == 0:
            captures.flush()
            if hasattr(captures._mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                captures._mmap.madvise(mmap.MADV_DONTNEED)
            mx.clear_cache()
            print("Captured calibration docs", i+1, flush=True)


def align(root, model):
    source = np.load(root / "source_fit.npy", mmap_mode="r")
    target = np.load(target_file(root, model), mmap_mode="r").transpose(2, 0, 1, 3, 4)
    indices, matrices, means = zip(*ridge_fit(source, target), strict=True)
    np.savez(map_file(root, model), indices=indices, matrices=np.stack(matrices), means=np.stack(means))


def previous(model):
    if model == "coder15":
        rows = json.loads(KV15.read_text())["cases"]
        return {r["id"]: {"exact": r["conditions"]["exact_native_5"],
                          "self64": r["conditions"]["native_64_5"],
                          "cross64": r["conditions"]["mapped_64_5"]} for r in rows}
    if model == "coder7":
        rows = json.loads(KV7.read_text())["cases"]
        return {r["id"]: {"exact": r["conditions"]["native_exact"],
                          "self64": r["conditions"]["native_64"],
                          "cross64": r["conditions"]["donor_64"]} for r in rows}
    return {}


def inputs(root, rows, worker, model, maps, prior):
    raw = np.load(root / "examples64_eval_source_raw.npy", mmap_mode="r")
    orig64 = np.load(root / "examples64_5.npy", mmap_mode="r")
    lengths = json.loads((root / "examples64_eval_source_lengths.json").read_text())
    offsets = np.cumsum([0] + lengths)
    for i, row in enumerate(rows):
        text = prompt(row, 5)
        prefix = worker.ids(text)
        header = worker.ids("\n" + row["header"])
        exact = worker.capture(prefix)
        native = worker.unrotate(exact)
        donor = raw[:, :, offsets[i]:offsets[i+1]]
        known = prior.get(row["id"], {})
        caches = {}
        if "exact" not in known:
            caches["exact"] = exact
        # Interleave budgets. Every mapped arm uses the same map fitted at 64 slots.
        for k in SLOTS:
            if f"self{k}" not in known:
                caches[f"self{k}"] = worker.inject(pool(native, k))
            if f"cross{k}" not in known:
                source_slots = orig64[i] if k == 64 else pool(donor, k)
                caches[f"cross{k}"] = worker.inject(mapped(source_slots, maps))
        yield row, header, caches, {
            "prompt_tokens": len(prefix), "prompt_text_bytes": len(text.encode("utf-8")),
            "donor_tokens": lengths[i],
        }


def evaluate(root, model, rows, helpers):
    label, path, bits = MODELS[model]
    worker = Worker(path)
    header = worker.ids("\n" + rows[0]["header"])
    seed_prefix = worker.ids(prompt(rows[0], 5))
    exact = worker.capture(seed_prefix)
    roundtrip = worker.inject(worker.unrotate(exact).astype(np.float16))
    original_logits = worker.model(mx.array([header]), cache=exact)[0, -1].astype(mx.float32)
    reread_logits = worker.model(mx.array([header]), cache=roundtrip)[0, -1].astype(mx.float32)
    print("RoPE round-trip last-logit mean difference", float(mx.abs(original_logits-reread_logits).mean()),
          "same top token", int(mx.argmax(original_logits)) == int(mx.argmax(reread_logits)), flush=True)
    del exact, roundtrip, original_logits, reread_logits
    previous_rows = previous(model)
    snapshot = root / f"kv_sweep_{model}_progress.json"
    completed = json.loads(snapshot.read_text()) if snapshot.exists() else []
    assert [r["id"] for r in completed] == [r["id"] for r in rows[:len(completed)]]
    maps = load_maps(root, model)
    entries = islice(inputs(root, rows, worker, model, maps, previous_rows), len(completed), None)
    case_default, decode_default = {"coder7": (1, 3), "qwen34": (1, 1)}.get(model, (2, 8))
    case_batch = int(os.environ.get("KV_SWEEP_CASE_BATCH", case_default))
    decode_batch = int(os.environ.get("KV_SWEEP_DECODE_BATCH", decode_default))
    if case_batch <= 0 or decode_batch <= 0:
        raise ValueError("Case and decoding batch sizes must be positive")
    while group := list(islice(entries, case_batch)):
        heads, caches, meta = [], [], []
        for row, header, cases, _ in group:
            heads.extend([header] * len(cases))
            caches.extend(cases.values())
            meta.extend((row, name) for name in cases)
        decoded = greedy_batch(worker, heads, caches=caches, completion_batch_size=decode_batch)
        outcomes = {row["id"]: dict(previous_rows.get(row["id"], {})) for row, *_ in group}
        for (row, name), text in zip(meta, decoded, strict=True):
            code = helpers["clean_generated_body"](row["header"], text)
            outcomes[row["id"]][name] = score(code, row)
        for row, _, _, lengths in group:
            task = row["id"]
            completed.append({"id": task, **lengths, "conditions": outcomes[task]})
            print(len(completed), task, {name: v["pass"] for name, v in outcomes[task].items()}, flush=True)
        temporary = snapshot.with_suffix(".tmp")
        temporary.write_text(json.dumps(completed, indent=2) + "\n")
        temporary.replace(snapshot)
        mx.clear_cache()
    summary = {
        name: sum(row["conditions"][name]["pass"] for row in completed)
        for name in completed[0]["conditions"]
    }
    median_tokens = median(row["prompt_tokens"] for row in completed)
    result = {
        "model": label, "quantization_bits": bits, "summary": summary,
        "receiver_slot_bytes": worker.slot_bytes(), "native_prompt_tokens_median": median_tokens,
        "prompt_text_bytes_median": median(row["prompt_text_bytes"] for row in completed),
        "donor_prompt_tokens_median": median(row["donor_tokens"] for row in completed),
        "cases": completed,
    }
    hub = path / "hub.json"
    if hub.exists():
        result["model_revision"] = json.loads(hub.read_text())["sha"]
    destination = result_file(model)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(label, summary, "median prompt", median_tokens, "bytes per KV slot", worker.slot_bytes(), flush=True)


def audit(root, model, rows, helpers):
    measured = json.loads(result_file(model).read_text())["cases"]
    assert [row["id"] for row in rows] == [row["id"] for row in measured]
    wins = [(i, k) for i, row in enumerate(measured) for k in SLOTS if row["conditions"][f"cross{k}"]["pass"]]
    checks = []
    if wins:
        _, path, _ = MODELS[model]
        worker = Worker(path)
        raw = np.load(root / "examples64_eval_source_raw.npy", mmap_mode="r")
        orig64 = np.load(root / "examples64_5.npy", mmap_mode="r")
        lengths = json.loads((root / "examples64_eval_source_lengths.json").read_text())
        offsets = np.cumsum([0] + lengths)
        maps = load_maps(root, model)
        blank = {}
        for i, slots in wins:
            row = rows[i]
            header = worker.ids("\n" + row["header"])
            candidates = [j for j, other in enumerate(rows) if j != i and other["header"] == row["header"]]
            if not candidates:
                candidates = [j for j in range(len(rows)) if j != i]
            other = min(candidates, key=lambda j: (abs(lengths[j] - lengths[i]), j))
            source = raw[:, :, offsets[other]:offsets[other+1]]
            source_slots = orig64[other] if slots == 64 else pool(source, slots)
            cache = worker.inject(mapped(source_slots, maps))
            wrong = greedy_batch(worker, [header], caches=[cache])[0]
            if i not in blank:
                raw_blank = greedy_batch(worker, [header])[0]
                blank[i] = score(helpers["clean_generated_body"](row["header"], raw_blank), row)
            wrong_score = score(helpers["clean_generated_body"](row["header"], wrong), row)
            checks.append({"id": row["id"], "slots": slots, "wrong_donor_id": rows[other]["id"],
                           "wrong_donor": wrong_score, "header_only": blank[i]})
            print(row["id"], slots, wrong_score["pass"], blank[i]["pass"], flush=True)
    destination = Path("outputs") / f"results_neuralese_mbpp_kv_sizes_controls_{model}.json"
    destination.write_text(json.dumps({"successful_arms_only": True, "checks": checks}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    stage, model = args.stage.split("_", 1)
    root = args.checkpoint_dir
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit((4250 if model == "coder7" else 3500) * 1024**2)
    if stage == "capture":
        fit, *_ = datasets(root, upstream_helpers())
        capture(root, model, fit)
    elif stage == "align":
        align(root, model)
    elif stage in ("evaluate", "audit"):
        rows = with_demos(root, json.loads(SCALE.read_text())["cases"])
        (evaluate if stage == "evaluate" else audit)(root, model, rows, upstream_helpers())
    else:
        parser.error(f"Unknown stage {stage}")


if __name__ == "__main__":
    main()
