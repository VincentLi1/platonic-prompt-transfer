"""Memory-guarded 7B MBPP baselines on the established demonstration prompts."""
import argparse
import json
import os
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import make_prompt_cache

from neuralese_kv_pilot import Frozen, check, upstream_helpers
from neuralese_mbpp_examples import SCALE
from neuralese_mbpp_examples64 import STOP, with_demos
from neuralese_mbpp_qwen35 import full_text
from neuralese_mbpp_qwen35_passk import N, SEED, TEMPERATURE, TOP_K, VALUES, estimate, generate
from neuralese_mbpp_scale import score

MODEL = Path(os.environ.get("MBPP_CODER_7B_DIRECTORY", "work/qwen25_coder_7b"))
GREEDY = Path("outputs/results_neuralese_mbpp_qwen25_7b.json")
SAMPLED = Path("outputs/results_neuralese_mbpp_qwen25_7b_passk.json")
SAMPLE_BATCH = int(os.environ.get("MBPP_CODER_7B_SAMPLE_BATCH", "5"))


class Coder7B(Frozen):
    def __init__(self):
        self.model, self.tokenizer = load(str(MODEL), lazy=True)


def greedy_batch(worker, ids, *, caches=None, sampler=None, completion_batch_size=4):
    gen = BatchGenerator(worker.model, max_tokens=128, prefill_batch_size=1,
                         prefill_step_size=128, completion_batch_size=completion_batch_size,
                         stop_tokens=[[token] for token in worker.tokenizer.eos_token_ids],
                         sampler=sampler)
    try:
        uids = gen.insert(ids, caches=caches)
        outputs = {uid: [] for uid in uids}
        while responses := gen.next_generated():
            discard = []
            for item in responses:
                if item.finish_reason == "stop":
                    continue
                seq = outputs[item.uid]
                seq.append(item.token)
                if item.finish_reason is None and len(seq) >= 8:
                    text = worker.tokenizer.decode(seq)
                    if any(marker in text for marker in STOP):
                        discard.append(item.uid)
            if discard:
                gen.remove(discard)
        return [worker.tokenizer.decode(outputs[uid]) for uid in uids]
    finally:
        gen.close()


def greedy(worker, dataset, helper, root):
    snapshot = root / f"{MODEL.name}_greedy_progress.json"
    rows = json.loads(snapshot.read_text()) if snapshot.exists() else []
    for start in range(len(rows), len(dataset), 8):
        batch = dataset[start:start+8]
        texts = greedy_batch(worker, [full_text(worker, row, chat=False) for row in batch])
        for row, text in zip(batch, texts, strict=True):
            code = helper(row["header"], text)
            rows.append({"id": row["id"], **score(code, row)})
        print(len(rows), len(dataset), "pass", sum(r["pass"] for r in rows), flush=True)
        snapshot.write_text(json.dumps(rows, indent=2) + "\n")
    GREEDY.write_text(json.dumps({"model_revision": revision(), "quantization_bits": bits(),
                                 "passes": sum(r["pass"] for r in rows),
                                 "cases": rows}, indent=2) + "\n")


def revision():
    return json.loads((MODEL / "hub.json").read_text())["sha"]


def bits():
    return json.loads((MODEL / "config.json").read_text())["quantization"]["bits"]


def sample(worker, dataset, helper, root):
    snapshot = root / f"{MODEL.name}_passk_progress.json"
    pending = root / f"{MODEL.name}_passk_pending.json"
    rows = json.loads(snapshot.read_text()) if snapshot.exists() else []
    if not rows:
        greedy_rows = {r["id"]: r for r in json.loads(GREEDY.read_text())["cases"]}
        for row in dataset[:2]:
            raw, _ = worker.generate(full_text(worker, row, chat=False), make_prompt_cache(worker.model))
            single = helper(row["header"], raw)
            print("Single versus batch greedy", row["id"], single == greedy_rows[row["id"]]["code"], flush=True)
    for row in dataset[len(rows):]:
        ids = full_text(worker, row, chat=True)
        tests = row["core"] + row["edge"]
        entry = json.loads(pending.read_text()) if pending.exists() else None
        if entry is None or entry["id"] != row["id"]:
            greedy_raw, _ = worker.generate(ids, make_prompt_cache(worker.model))
            greedy_code = helper(row["header"], greedy_raw)
            entry = {"id": row["id"], "greedy_chat": check(greedy_code, tests, row["imports"]),
                     "greedy_chat_code": greedy_code, "samples": []}
            pending.write_text(json.dumps(entry) + "\n")
        samples = entry["samples"]
        for start in range(len(samples), N, SAMPLE_BATCH):
            mx.random.seed(SEED + 101 * row["id"] + start)
            draws = min(N - start, SAMPLE_BATCH)
            for raw in generate(worker, ids, prune=True, draws=draws):
                code = helper(row["header"], raw)
                samples.append({"code": code, "pass": check(code, tests, row["imports"])})
            pending.write_text(json.dumps(entry) + "\n")
            mx.clear_cache()
        passes = sum(s["pass"] for s in samples)
        rows.append({**entry, "sample_passes": passes})
        print(len(rows), row["id"], entry["greedy_chat"], passes, flush=True)
        snapshot.write_text(json.dumps(rows, indent=2) + "\n")
    SAMPLED.write_text(json.dumps({"model_revision": revision(), "quantization_bits": bits(),
                                  "draws_per_task": N,
                                  "temperature": TEMPERATURE, "top_k": TOP_K,
                                  "greedy_chat": sum(r["greedy_chat"] for r in rows),
                                  "pass_at_k": {str(k): sum(estimate(r["sample_passes"], k) for r in rows)/len(rows)
                                                for k in VALUES},
                                  "cases": rows}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("greedy7", "sample7"))
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit((4300 if bits() == 3 else 5200) * 1024**2)
    dataset = with_demos(args.checkpoint_dir, json.loads(SCALE.read_text())["cases"])
    helper = upstream_helpers()["clean_generated_body"]
    worker = Coder7B()
    if args.stage == "greedy7":
        greedy(worker, dataset, helper, args.checkpoint_dir)
    else:
        sample(worker, dataset[:16], helper, args.checkpoint_dir)


if __name__ == "__main__":
    main()
