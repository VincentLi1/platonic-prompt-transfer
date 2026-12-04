"""Sample ten independent code continuations per MBPP task."""
import argparse
import json
from math import comb
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache

from neuralese_kv_pilot import Frozen, check, upstream_helpers
from neuralese_mbpp_examples import SCALE
from neuralese_mbpp_examples64 import STOP, with_demos
from neuralese_mbpp_qwen35 import Qwen35, RESULT as GREEDY, full_text

RESULT = Path("outputs/results_neuralese_mbpp_qwen35_passk.json")
OLDER_RESULT = Path("outputs/results_neuralese_mbpp_qwen25_passk.json")
N = 10
VALUES = (1, 3, 5, 10)
TEMPERATURE = 0.7
TOP_K = 40
SEED = 91427


def repeat(array, count):
    return mx.repeat(array, count, axis=0) if array is not None else None


def replicate_cache(cache, count):
    expanded = []
    for entry in cache:
        if isinstance(entry, KVCache):
            keys, values, offset = entry.state
            clone = KVCache()
            clone.state = repeat(keys, count), repeat(values, count), offset
        elif isinstance(entry, ArraysCache):
            states, padding, lengths = entry.state
            clone = ArraysCache(size=len(states))
            clone.state = [repeat(value, count) for value in states], repeat(padding, count), repeat(lengths, count)
        else:
            raise TypeError(type(entry))
        expanded.append(clone)
    return expanded


def generate(worker, ids, *, prune, draws=N):
    prefix = make_prompt_cache(worker.model)
    prefill = worker.model(mx.array([ids]), cache=prefix)[:, -1]
    cache = replicate_cache(prefix, draws)
    logits = repeat(prefill, draws)
    outputs = [[] for _ in range(draws)]
    active = list(range(draws))
    finished = [False] * draws
    for step in range(128):
        top_ids = mx.argpartition(-logits, TOP_K-1, axis=-1)[:, :TOP_K]
        top_logits = mx.take_along_axis(logits, top_ids, axis=-1).astype(mx.float32)
        sampled = mx.random.categorical(top_logits / TEMPERATURE, axis=-1)
        next_ids = mx.take_along_axis(top_ids, sampled[:, None], axis=-1)
        keep = []
        for pos, (idx, token) in enumerate(zip(active, next_ids[:, 0].tolist(), strict=True)):
            if finished[idx] or token in worker.tokenizer.eos_token_ids:
                finished[idx] = True
                continue
            outputs[idx].append(token)
            if step < 7 or not any(marker in worker.tokenizer.decode(outputs[idx]) for marker in STOP):
                keep.append(pos)
            else:
                finished[idx] = True
        if not keep:
            break
        if prune and len(keep) != len(active):
            indices = mx.array(keep)
            for entry in cache:
                if isinstance(entry, KVCache):
                    keys, values, offset = entry.state
                    entry.state = keys[indices], values[indices], offset
                else:
                    entry.filter(indices)
            next_ids = next_ids[indices]
            active = [active[pos] for pos in keep]
        logits = worker.model(next_ids, cache=cache)[:, -1]
    return [worker.tokenizer.decode(seq) for seq in outputs]


def estimate(successes, k):
    return 1 - comb(N-successes, k) / comb(N, k) if N-successes >= k else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("sample", "sample_old"))
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    dataset = with_demos(args.checkpoint_dir, json.loads(SCALE.read_text())["cases"])
    older = args.stage == "sample_old"
    worker = Frozen("1.5B") if older else Qwen35()
    helper = upstream_helpers()["clean_generated_body"]
    greedy = json.loads(GREEDY.read_text())
    prior = {row["id"]: row["conditions"]["qwen35_chat"]["pass"] for row in greedy["cases"]}
    snapshot = args.checkpoint_dir / ("qwen25_passk_progress.json" if older else "qwen35_passk_progress.json")
    completed = {row["id"]: row for row in json.loads(snapshot.read_text())} if snapshot.exists() else {}
    rows = []
    for i, row in enumerate(dataset, 1):
        if row["id"] in completed:
            rows.append(completed[row["id"]])
            continue
        mx.random.seed(SEED + row["id"])
        results = []
        text_ids = full_text(worker, row, chat=True)
        if older:
            greedy_raw, _ = worker.generate(text_ids, make_prompt_cache(worker.model))
            greedy_code = helper(row["header"], greedy_raw)
            greedy_chat = check(greedy_code, row["core"] + row["edge"], row["imports"])
            greedy_details = {"greedy_chat_code": greedy_code}
        else:
            greedy_chat = prior[row["id"]]
            greedy_details = {}
        samples = generate(worker, text_ids, prune=older)
        for raw in samples:
            code = helper(row["header"], raw)
            passed = check(code, row["core"] + row["edge"], row["imports"])
            results.append({"code": code, "pass": passed})
        passed = sum(sample["pass"] for sample in results)
        rows.append({"id": row["id"], "greedy_chat": greedy_chat, "sample_passes": passed,
                     "distinct_programs": len({s["code"] for s in results}), "samples": results,
                     **greedy_details})
        print(i, row["id"], passed, flush=True)
        if i % 4 == 0:
            snapshot.write_text(json.dumps(rows, indent=2) + "\n")
    total = len(rows)
    estimates = {str(k): sum(estimate(row["sample_passes"], k) for row in rows) / total for k in VALUES}
    greedy_rate = sum(row["greedy_chat"] for row in rows) / total
    summary = {
        "pass_at_k": estimates, "solved_in_ten": sum(row["sample_passes"] > 0 for row in rows),
        "greedy_chat": sum(row["greedy_chat"] for row in rows),
        "percent_of_greedy_chat": {k: score / greedy_rate * 100 for k, score in estimates.items()},
    }
    result = OLDER_RESULT if older else RESULT
    result.write_text(json.dumps({"draws_per_task": N, "temperature": TEMPERATURE, "top_k": TOP_K,
                                  "seed_offset": SEED, "summary": summary, "cases": rows},
                                 indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
