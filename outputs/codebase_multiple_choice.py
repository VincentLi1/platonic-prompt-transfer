"""Constrained single-token answers for the held-out repository binding task."""
import argparse
import json
from pathlib import Path
import random

import mlx.core as mx
import numpy as np

from codebase_latent_transfer import COLORS, DEMO, Worker, build_code
from codebase_transfer_diagnostics import QWEN, ROUTE_INSTRUCTION, capture, cases, projected, read_donor

LETTERS = "ABCDEF"
CHOICE_INSTRUCTION = "Read the Python files. Follow the code exactly. Answer with the letter of the correct option."


def log_probs(logits):
    return logits - np.logaddexp.reduce(logits)


def original_prompt(worker, code, question, instruction, options, patch):
    carrier = "slots" if patch is not None else None
    ids, positions = worker.encode(code, question, carrier=carrier, instruction=instruction)
    logits = worker.forward(ids, carrier=carrier, positions=positions, patch=patch)
    scores = {}
    for option in options:
        spellings = [worker.t.encode(text, add_special_tokens=False) for text in (option, " " + option)]
        tokens = {indices[0] for indices in spellings if len(indices) == 1}
        assert tokens, option
        scores[option] = float(max(logits[i] for i in tokens))
    return {"choice": max(scores, key=scores.get), "option_scores": scores,
            "greedy_token": worker.t.decode([int(logits.argmax())])}


def multiple_choice(worker, code, question, options, patch):
    choices = "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, options))
    carrier = "slots" if patch is not None else None
    ids, positions = worker.encode(code, question + "\n\n" + choices,
                                   carrier=carrier, instruction=CHOICE_INSTRUCTION)
    prompt = worker.t.decode(ids, clean_up_tokenization_spaces=False)
    answer_ids = []
    for letter in LETTERS:
        extended = worker.t.encode(prompt + letter, add_special_tokens=False)
        assert extended[:-1] == ids and worker.t.decode(extended[-1:]) == letter
        answer_ids.append(extended[-1])
    assert len(set(answer_ids)) == len(LETTERS)
    logits = worker.forward(ids, carrier=carrier, positions=positions, patch=patch)
    constrained = log_probs(logits[answer_ids])
    rank = int(constrained.argmax())
    return {"choice": options[rank], "answer_letter": LETTERS[rank],
            "unrestricted_token": worker.t.decode([int(logits.argmax())]),
            "allowed_probability": float(np.exp(log_probs(logits)[answer_ids]).sum()),
            "probability_by_letter": dict(zip(LETTERS, np.exp(constrained).astype(float).tolist())),
            "answer_token_ids": answer_ids}


def main(root):
    worker = Worker(root, "2B")
    train, test, familiar = cases()
    n = len(train)
    native = capture(worker, train + test, "short")
    familiar_native = capture(worker, familiar, "short")
    donor = read_donor(root)
    source, target, held_out = donor["short"][:n], native[:n], donor["short"][n:]
    mapped = projected(source, target, held_out)
    self_states = native[n:]
    banks = {
        "blank": None,
        "full_source": None,
        "mapped": mapped,
        "shuffled": projected(source, target, held_out, shuffled=True),
        "familiar": projected(donor["familiar"], familiar_native, held_out),
        "self": self_states,
        "mapped_values_native_registry": np.concatenate((mapped[:, :6], self_states[:, 6:]), axis=1),
    }
    output = []
    for i, row in enumerate(test):
        query = row["questions"][1]
        expected_route = row["names"][query["file"]]
        mode = row["modes"][query["mode"]]
        questions = (
            ("route", f'Which function is stored in HANDLERS under the key "{mode}"?',
             row["names"], expected_route, ROUTE_INSTRUCTION),
            ("value", f"What color does {expected_route}() return?", COLORS, query["answer"], DEMO),
            ("join", query["text"], COLORS, query["answer"], DEMO),
        )
        scaffold, full = build_code(row, blank=True), build_code(row)
        for task_index, (task, question, options, truth, instruction) in enumerate(questions):
            order = list(options)
            random.Random(7193 + 97 * row["pair"] + task_index).shuffle(order)
            orders = (order, order[::-1])
            results = {}
            for name, bank in banks.items():
                code = full if name == "full_source" else scaffold
                patch = None if bank is None else bank[i]
                results[name] = {
                    "original_prompt_constrained": original_prompt(worker, code, question, instruction,
                                                                    options, patch),
                    "multiple_choice": [multiple_choice(worker, code, question, order, patch)
                                        for order in orders],
                }
            output.append({"pair": row["pair"], "arm": row["arm"], "task": task,
                           "question": question, "answer": truth, "choice_orders": orders, "conditions": results})
        print(f"Scored held-out case {i+1}/{len(test)}", flush=True)
    report = {"cases": output, "choice_instruction": CHOICE_INSTRUCTION,
              "answer_format": list(LETTERS), "peak_mlx_bytes": mx.get_peak_memory()}
    Path("outputs/results_codebase_multiple_choice.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=QWEN)
    parser.add_argument("--stage", choices=("evaluate",), default="evaluate")
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    main(args.checkpoint_dir)
