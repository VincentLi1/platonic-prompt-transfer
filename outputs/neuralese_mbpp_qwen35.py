"""Run the established 64-case MBPP full-text baseline on Qwen3.5-2B."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from neuralese_kv_pilot import Frozen, upstream_helpers
from neuralese_mbpp_examples import SCALE, prompt
from neuralese_mbpp_examples64 import OUTPUT as OLD_RESULT, with_demos
from neuralese_mbpp_scale import score

MODEL = Path("work/codebase_transfer_qwen35/2B")
RESULT = Path("outputs/results_neuralese_mbpp_qwen35.json")


class Qwen35(Frozen):
    def __init__(self):
        self.model, self.tokenizer = load(str(MODEL))


def full_text(worker, row, chat):
    spec = prompt(row, 5)
    if not chat:
        return worker.ids(spec) + worker.ids("\n" + row["header"])
    request = spec + "\nComplete the function below. Output only the Python function, with no explanation."
    prefix = worker.tokenizer.apply_chat_template(
        [{"role": "user", "content": request}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return worker.ids(prefix + row["header"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("evaluate",))
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    dataset = with_demos(args.checkpoint_dir, json.loads(SCALE.read_text())["cases"])
    previous = {row["id"]: row["conditions"]["text_5"]
                for row in json.loads(OLD_RESULT.read_text())["cases"]}
    helper = upstream_helpers()["clean_generated_body"]
    worker = Qwen35()
    rows = []
    for i, row in enumerate(dataset, 1):
        conditions = {"qwen25_original": previous[row["id"]]}
        for chat, name in ((False, "qwen35_original"), (True, "qwen35_chat")):
            ids = full_text(worker, row, chat)
            raw, tokens = worker.generate(ids, make_prompt_cache(worker.model))
            code = helper(row["header"], raw)
            conditions[name] = score(code, row) | {"generated_tokens": tokens, "raw": raw, "prompt_tokens": len(ids)}
        result = {key: row[key] for key in ("id", "spec", "header", "core", "edge", "imports", "demonstrations")}
        rows.append({**result, "conditions": conditions})
        print(i, row["id"], {k: v["pass"] for k,v in conditions.items()}, flush=True)
    summary = {name: sum(row["conditions"][name]["pass"] for row in rows) for name in rows[0]["conditions"]}
    RESULT.write_text(json.dumps({"models": ["Qwen2.5-Coder-1.5B-Instruct 4-bit",
                                            "Qwen3.5-2B 4-bit"],
                                  "qwen35_checkpoint_revision": "674aaa7240b91e8012fcad5d791b7dfe5ba90207",
                                  "summary": summary, "cases": rows}, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
