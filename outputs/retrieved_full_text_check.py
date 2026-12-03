"""Audit full-text passage accuracy under letter and direct-name prompts."""
from pathlib import Path
import json

import mlx.core as mx

from codebase_jcomm import blocks, tokens
from codebase_latent_transfer import Worker
from codebase_transfer_diagnostics import QWEN
from retrieved_text_calibration import EVENTS, encode, LETTERS


def main():
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    worker = Worker(QWEN, "2B")
    letters = tokens(worker, LETTERS)
    rows = json.loads(Path("outputs/results_retrieved_text_calibration.json").read_text())["cases"]
    results = []
    for row in rows:
        q, passage, options = (row[k] for k in ("question","passage","options"))
        clean = f"The current location of the {EVENTS[row['pair']]} exhibit is Room {row['answer']}."
        def mc(text):
            _, logits = blocks(worker, encode(worker, q, options, text))
            return options[int(logits[letters].argmax())]

        def name(text):
            evidence = f"Retrieved passage:\n{text}\n\n" if text else ""
            msg = f"Use the evidence to answer. Give only the room name.\n\n{evidence}{q}"
            prompt = worker.t.apply_chat_template([{"role":"user","content":msg}],
                      tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = worker.t.encode(prompt + "The current room is", add_special_tokens=False)
            _, logits = blocks(worker, ids)
            candidates = {}
            for opt in options:
                form = worker.t.encode(" "+opt, add_special_tokens=False)
                assert len(form)==1, (opt,form)
                candidates[opt] = float(logits[form[0]])
            first = int(logits.argmax())
            piece = worker.t.decode([first]).strip()
            greedy_name = piece
            if piece == "Room":
                _, after_room = blocks(worker, ids + [first])
                greedy_name = worker.t.decode([int(after_room.argmax())]).strip()
            return {"constrained":max(candidates,key=candidates.get),
                    "greedy":piece, "greedy_room_name":greedy_name}
        results.append({key:row[key] for key in ("pair","arm","order_index","answer")} | {
              "original_full_mc":row["conditions"]["full_passage"]["choice"],
              "fact_only_mc":mc(clean), "full_name":name(passage), "blank_name":name("")
        })
    Path("outputs/results_retrieved_full_text_check.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
