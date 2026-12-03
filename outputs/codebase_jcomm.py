"""One-step GEAR, H and J messages, and name-list calibration for code QA."""
import argparse
import json
from pathlib import Path
import random

import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

from codebase_latent_transfer import COLORS, Worker, build_code
from codebase_multiple_choice import CHOICE_INSTRUCTION, LETTERS, multiple_choice
from codebase_transfer_diagnostics import QWEN, capture, cases, projected, read_donor

ROOT = Path("work/codebase_jcomm")
HINT = CHOICE_INSTRUCTION + " A sender hint will follow before your final answer."
CUE = "\nFinal answer (one letter):"
RIDGE = 1e-3


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def arr(value):
    return np.array(value.astype(mx.float32))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def softmax(x):
    z = np.exp(x - x.max())
    return z / z.sum()


def tokens(worker, words):
    ids = [worker.t.encode(word, add_special_tokens=False) for word in words]
    assert all(len(v) == 1 for v in ids), list(zip(words, ids))
    return [v[0] for v in ids]


def depth(worker):
    return len(worker.dec.layers) - 3


def advance(worker, state, start=0, stop=None):
    stop = len(worker.dec.layers) if stop is None else stop
    attention = create_attention_mask(state, None)
    recurrent = create_ssm_mask(state, None)
    for block in worker.dec.layers[start:stop]:
        state = block(state, recurrent if block.is_linear else attention, None)
    return state


def blocks(worker, ids, *, soft=None, write=None, add=False, position=None):
    state = worker.dec.embed_tokens(mx.array([ids]))
    if soft is not None:
        state[0, position] = mx.array(soft, dtype=state.dtype)
    state = advance(worker, state, stop=depth(worker))
    early = arr(state[0, position if position is not None else -1])
    if write is not None:
        change = mx.array(write, dtype=state.dtype)
        state[0, position] = state[0, position] + change if add else change
    final = advance(worker, state, start=depth(worker))
    logits = worker.head(worker.norm(final[:, -1:, :]))[0, -1]
    return early, arr(logits)


def j_dictionary(worker, anchor_ids):
    from mlx_lm.models import qwen3_next

    def differentiable_attention(q, k, v, cache, scale, mask):
        assert cache is None
        groups = q.shape[1] // k.shape[1]
        k, v = mx.repeat(k, groups, axis=1), mx.repeat(v, groups, axis=1)
        scores = (q.astype(mx.float32) * scale) @ k.astype(mx.float32).swapaxes(-1, -2)
        if isinstance(mask, str):
            assert mask == "causal"
            positions = mx.arange(q.shape[-2])
            scores = mx.where(positions[:, None] >= positions[None, :], scores, -float("inf"))
        elif mask is not None:
            scores = mx.where(mask, scores, -float("inf")) if mask.dtype == mx.bool_ else scores + mask
        return (mx.softmax(scores, axis=-1) @ v.astype(mx.float32)).astype(q.dtype)

    effective = (worker.dec.embed_tokens(mx.array(anchor_ids)) * worker.norm.weight).astype(mx.float32)
    states = []
    for text in ("Read the code and give a single answer.", "Name the item specified by the question."):
        ids = worker.t.encode(text, add_special_tokens=False)
        h = advance(worker, worker.dec.embed_tokens(mx.array([ids])), stop=depth(worker))
        mx.eval(h)
        states.append(h)
    # Use differentiable recurrence in the suffix. Inference uses the native kernels.
    suffix = worker.dec.layers[depth(worker):]
    native_attention = qwen3_next.scaled_dot_product_attention
    qwen3_next.scaled_dot_product_attention = differentiable_attention
    rows = []
    try:
        for block in suffix:
            block.train()
        for weights in effective:
            gradients = []
            for h in states:
                grad = mx.grad(lambda x: (advance(worker, x, start=depth(worker))[0, -1]
                                          .astype(mx.float32) * weights).sum())(h)
                gradients.append(arr(grad[0, -1]))
            rows.append(np.mean(gradients, axis=0))
    finally:
        qwen3_next.scaled_dot_product_attention = native_attention
        for block in suffix:
            block.eval()
    return unit(np.stack(rows).astype(np.float64))


def anchor_words(test):
    row = test[0]
    return [*LETTERS, *(" " + v for v in row["names"]), *(" " + v for v in COLORS),
            " function", " return", " name", " value", " registry", " color"]


def name_calibration(worker, names, *, registry_context=False):
    result = []
    prefixes = ('HANDLERS = {\n    "example":', 'HANDLERS = {\n    "probe":',
                'HANDLERS = {\n    "calibration":') if registry_context else (
                    "Identifier:", "Function name:", "Reference to")
    for prefix in prefixes:
        positions = []
        for name in names:
            text = f"{prefix} {name}"
            ids = worker.t.encode(text, add_special_tokens=False)
            positions.append(worker.forward(ids, carrier="slots", positions=[len(ids)-1], capture=True)[0])
        result.append(positions)
    return np.asarray(result)


def queries(row):
    join = row["questions"][1]
    name = row["names"][join["file"]]
    mode = row["modes"][join["mode"]]
    specs = (("route", row["names"], name, f'Which function is stored in HANDLERS under the key "{mode}"?'),
             ("join", COLORS, join["answer"], join["text"]))
    for idx, (kind, labels, truth, question) in enumerate(specs):
        order = list(labels)
        random.Random(7193 + 97 * row["pair"] + 2 * idx).shuffle(order)
        for order_index, items in enumerate((order, order[::-1])):
            yield kind, question, truth, items, order_index


def prompt(worker, code, question, options, instruction=CHOICE_INSTRUCTION):
    menu = "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, options))
    ids, _ = worker.encode(code, f"{question}\n\n{menu}", instruction=instruction)
    text = worker.t.decode(ids, clean_up_tokenization_spaces=False)
    answer_ids = tokens(worker, LETTERS)
    for letter, tid in zip(LETTERS, answer_ids):
        assert worker.t.encode(text + letter, add_special_tokens=False) == ids + [tid]
    return ids, answer_ids


def query_message(worker, row, question, options, dictionary):
    ids, answer_ids = prompt(worker, build_code(row), question, options)
    _, logits = blocks(worker, ids)
    p = softmax(logits[answer_ids] / 0.6)
    embeddings = arr(worker.dec.embed_tokens(mx.array(answer_ids)))
    normals = unit(embeddings)
    kernel = np.exp(normals @ normals.T - 1)
    weights = p * (kernel @ p)
    weights /= weights.sum()
    consumed, _ = blocks(worker, [*ids, answer_ids[0]], soft=weights @ embeddings, position=len(ids))
    return {"p": p.tolist(), "q": weights.tolist(), "state": consumed.tolist(),
            "J": (dictionary @ unit(consumed)).tolist(), "guess": options[int(p.argmax())]}


def source(root):
    worker = Worker(QWEN, "0.8B")
    train, test, _ = cases()
    words = anchor_words(test)
    dictionary = j_dictionary(worker, tokens(worker, words))
    np.save(root / "names_source.npy", name_calibration(worker, test[0]["names"]))
    print("Sender dictionary and list-only anchors ready", flush=True)
    records = []
    for row in train + test:
        for kind, question, truth, order, order_index in queries(row):
            message = query_message(worker, row, question, order, dictionary)
            records.append({"pair": row["pair"], "arm": row["arm"], "train": row["train"], "task": kind,
                            "question": question, "expected": truth, "order": order, "order_index": order_index,
                            **message})
    save(root / "sender.json", {"words": words, "records": records})


def list_banks(worker, root, train, test):
    _, _, familiar = cases()
    source = read_donor(QWEN)
    n = len(train)
    held = source["short"][n:]
    target = capture(worker, train + test, "short")
    regular = projected(source["short"][:n], target[:n], held)
    broad = projected(source["familiar"], capture(worker, familiar, "short"), held)
    names = projected(np.load(root / "names_source.npy"), name_calibration(worker, test[0]["names"]),
                      held[:, 6:])
    combined = np.concatenate([regular[:, :6], names], axis=1)
    return {"indexed_original": regular, "indexed_familiar": broad, "indexed_names_only_registry": combined}


def target(root):
    worker = Worker(QWEN, "2B")
    train, test, _ = cases()
    data = json.loads((root / "sender.json").read_text())
    records = data["records"]
    names_by_case = {(row["pair"], row["arm"]): (i,row) for i,row in enumerate(test)}
    train_by_case = {(row["pair"], row["arm"]): row for row in train}
    dictionary = j_dictionary(worker, tokens(worker, data["words"]))
    ref = dictionary.T @ np.linalg.inv(dictionary @ dictionary.T + RIDGE * np.eye(len(dictionary)))
    letter_ids = tokens(worker, LETTERS)
    embeddings = arr(worker.dec.embed_tokens(mx.array(letter_ids)))
    radius = np.mean(np.linalg.norm(embeddings, axis=-1))
    cue = worker.t.encode(CUE, add_special_tokens=False)
    neutral = worker.t.encode("?", add_special_tokens=False)
    assert len(neutral) == 1
    known = [record for record in records if record["train"]]
    source_states = np.asarray([record["state"] for record in known])
    target_states = []
    for record in known:
        full = train_by_case[record["pair"], record["arm"]]
        ids, _ = prompt(worker, build_code(full), record["question"], record["order"])
        weights = np.asarray(record["q"])
        h = radius * unit(weights @ embeddings)
        state, _ = blocks(worker, [*ids, neutral[0]], soft=h, position=len(ids))
        target_states.append(state)
    queries_mapped = projected(source_states[None], np.stack(target_states)[None],
                               np.asarray([r["state"] for r in records if not r["train"]])[None])[0]
    banks = list_banks(worker, root, train, test)
    print("Receiver dictionary and query-state map ready", flush=True)
    held = [r for r in records if not r["train"]]
    output = []
    by_identity = {(r["pair"],r["arm"],r["task"],r["order_index"]):r for r in held}
    for i, (record, state) in enumerate(zip(held, queries_mapped)):
        row_id, row = names_by_case[record["pair"], record["arm"]]
        code = build_code(row, blank=True)
        question, order = record["question"], record["order"]
        ids, _ = prompt(worker, code, question, order, HINT)
        position = len(ids)
        framed = [*ids, neutral[0], *cue]
        w = np.asarray(record["q"])
        soft = radius * unit(w @ embeddings)
        hard = embeddings[w.argmax()]
        partner = by_identity[record["pair"],record["arm"] ^ 1,record["task"],record["order_index"]]
        assert record["order"] == partner["order"]
        swapped = radius * unit(np.asarray(partner["q"]) @ embeddings)
        variants = {
            "blank_hint": (None, None, False),
            "hard_sender_letter": (hard, None, False),
            "H": (soft, None, False),
            "H_opposite": (swapped, None, False),
            "query_state_procrustes": (None, state, False),
        }
        scores, bases = {}, {}
        for key, (inp, patch, add) in variants.items():
            bases[key], logits = blocks(worker, framed, soft=inp, write=patch, add=add, position=position)
            p = softmax(logits[letter_ids])
            scores[key] = {"answer": order[int(p.argmax())], "probabilities": p.tolist()}
        for key, base_key, inp, message in (
            ("J", "blank_hint", None, record["J"]),
            ("H_plus_J", "H", soft, record["J"]),
            ("H_plus_opposite_J", "H", soft, partner["J"]),
        ):
            delta = np.linalg.norm(bases[base_key]) * (ref @ np.asarray(message))
            _, logits = blocks(worker, framed, soft=inp, write=delta, add=True, position=position)
            p = softmax(logits[letter_ids])
            scores[key] = {"answer": order[int(p.argmax())], "probabilities": p.tolist()}
        for name, bank in banks.items():
            evidence = multiple_choice(worker, code, question, order, bank[row_id])
            scores[name] = {"answer": evidence["choice"], "probabilities": list(evidence["probability_by_letter"].values())}
        scores["sender_direct"] = {"answer": record["guess"], "probabilities": record["p"]}
        output.append({"pair": row["pair"], "arm": row["arm"], "task": record["task"],
                       "question": question, "order": order, "order_index": record["order_index"],
                       "expected": record["expected"], "scores": scores, "sender_H": record["q"],
                       "sender_J": record["J"]})
        if (i+1) % 4 == 0:
            print(f"Scored {i+1}/{len(held)} messages", flush=True)
    save(Path("outputs/results_codebase_jcomm.json"),
         {"anchor_words": data["words"], "depth_one_based": depth(worker), "rows": output,
          "device_peak_bytes": mx.get_peak_memory()})


def name_slots_source(root):
    _, test, _ = cases()
    worker = Worker(QWEN, "0.8B")
    np.save(root / "names_registry_source.npy", name_calibration(worker, test[0]["names"], registry_context=True))


def name_slots_target(root):
    worker = Worker(QWEN, "2B")
    train, test, _ = cases()
    names = test[0]["names"]
    donor = read_donor(QWEN)
    n = len(train)
    held = donor["short"][n:]
    native = capture(worker, train, "short")
    colors = projected(donor["short"][:n], native, held)[:, :6]
    sender = np.load(root / "names_registry_source.npy")
    receiver = name_calibration(worker, names, registry_context=True)
    fitted = projected(sender, receiver, held[:, 6:])
    a, b = sender.mean(0), receiver.mean(0)
    center = a.mean(0)
    candidate_scores = unit(held[:, 6:] - center) @ unit(a - center).T
    weights = np.asarray([[softmax(row / 0.1) for row in table] for table in candidate_scores])
    direct_bank = weights @ b
    results = []
    for i, row in enumerate(test):
        scaffold = build_code(row, blank=True)
        for kind, question, truth, options, order_index in queries(row):
            scores = {}
            for key, registry in (("registry_context_map", fitted), ("soft_identifier_packet", direct_bank)):
                result = multiple_choice(worker, scaffold, question, options,
                                         np.concatenate((colors[i], registry[i]), axis=0))
                scores[key] = {"answer": result["choice"],
                               "probabilities": list(result["probability_by_letter"].values())}
            results.append({"pair": row["pair"], "arm": row["arm"], "task": kind,
                            "order_index": order_index, "expected": truth, "scores": scores})
        print(f"Scored roster case {i+1}/{len(test)}", flush=True)
    pointers = [{"pair": row["pair"], "arm": row["arm"], "expected": [names[j] for j in row["routes"]],
                 "predicted": [names[int(x.argmax())] for x in weights[i]], "weights": weights[i].tolist()}
                for i, row in enumerate(test)]
    save(Path("outputs/results_codebase_jcomm_roster.json"),
         {"names": names, "rows": results, "sender_pointer_probes": pointers})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("source", "target", "roster_source", "roster_target"), required=True)
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    stages = {"source": source, "target": target,
              "roster_source": name_slots_source, "roster_target": name_slots_target}
    stages[args.stage](args.checkpoint_dir)
