"""Disentangle return-value transfer, identifier transfer, and cross-file lookup."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from codebase_latent_transfer import QWEN35_REVISIONS, Worker, build_code, dataset
from jspace_qwen_vl import fit_map

LFM = Path("work/codebase_transfer_lfm")
QWEN = Path("work/codebase_transfer_qwen35")
REVISIONS = {"1.2B": "7ccafdb04c36936f4f1c4685198c6c9a40275932",
             "2.6B": "04efa23776ce61ec34ec95ec34c859854c89542b"}
ROUTE_INSTRUCTION = "Read the Python files. Answer with exactly the function identifier, without parentheses."


def cases():
    rows = list(dataset())
    train = [row for row in rows if row["train"]]
    test = [row for row in rows if not row["train"]]
    familiar = [{**row, "names": test[0]["names"], "modes": test[0]["modes"]} for row in train]
    # The familiarity control changes identifiers, leaving training associations and size fixed.
    assert all(a["values"] != b["values"] and a["routes"] != b["routes"] for a in familiar for b in test)
    return train, test, familiar


def capture(worker, rows, length):
    return np.stack([worker.capture(row, length, "slots") for row in rows])


def source(root, model):
    worker = Worker(root, model)
    train, test, familiar = cases()
    result = {"familiar": capture(worker, familiar, "short")}
    if root != QWEN:
        for length in ("short", "long"):
            result[length] = capture(worker, train + test, length)
            print(f"{model}: captured {length} snapshots", flush=True)
    np.savez(root / "diagnostic_donor.npz", **result)


def projected(source_train, target_train, source_test, *, by_type=False, shuffled=False):
    groups = (slice(0, 6), slice(6, None)) if by_type else (slice(None),)
    result = []
    for group in groups:
        a = source_train[:, group].reshape(-1, source_train.shape[-1])
        b = target_train[:, group].reshape(-1, target_train.shape[-1])
        src_mean, dst_mean = a.mean(0), b.mean(0)
        matrix = fit_map(a - src_mean, b - dst_mean, shuff=shuffled)
        result.append((source_test[:, group] - src_mean) @ matrix + dst_mean)
    return np.concatenate(result, axis=1)


def score_route(worker, scaffold, mode, names, patch):
    question = f'Which function is stored in HANDLERS under the key "{mode}"?'
    ids, positions = worker.encode(scaffold, question, carrier="slots" if patch is not None else None,
                                   instruction=ROUTE_INSTRUCTION)
    pieces = []
    for _ in range(4):
        logits = worker.forward(ids + pieces, carrier="slots" if patch is not None else None,
                                positions=positions, patch=patch)
        pieces.append(int(logits.argmax()))
        answer = worker.t.decode(pieces).strip().casefold()
        if answer in names or (answer and all(not name.startswith(answer) for name in names)):
            return answer
    return worker.t.decode(pieces).strip().casefold()


def diagnose(worker, train, test, donor, target, target_familiar):
    n = len(train)
    a, b, v = donor["short"][:n], target[:n], donor["short"][n:]
    src_familiar = donor["familiar"]
    fitted = {
        "mapped": projected(a, b, v),
        "by_type": projected(a, b, v, by_type=True),
        "familiar_names": projected(src_familiar, target_familiar, v),
        "familiar_names_by_type": projected(src_familiar, target_familiar, v, by_type=True),
        "shuffled": projected(a, b, v, shuffled=True),
        "native": target[n:],
    }
    fitted["mapped_values_native_routes"] = np.concatenate(
        [fitted["mapped"][:, :6], fitted["native"][:, 6:]], axis=1)
    fitted["native_values_mapped_routes"] = np.concatenate(
        [fitted["native"][:, :6], fitted["mapped"][:, 6:]], axis=1)
    rows = []
    for i, row in enumerate(test):
        join = row["questions"][1]
        function = row["names"][join["file"]]
        mode = row["modes"][join["mode"]]
        look_up = f"What color does {function}() return?"
        full, scaffold = build_code(row), build_code(row, blank=True)
        variants = {}
        for key, bank in {"source_text": None, **fitted}.items():
            text = full if bank is None else scaffold
            patch = {} if bank is None else {"carrier": "slots", "patch": bank[i]}
            route = score_route(worker, text, mode, row["names"], None if bank is None else bank[i])
            variants[key] = {"route_only": route, "value_given_route": worker.score(text, look_up, **patch),
                             "join": worker.score(text, join["text"], **patch)}
            if route in row["names"] and key in ("mapped", "familiar_names", "native"):
                follow_up = f"What color does {route}() return?"
                variants[key]["two_pass_join"] = worker.score(text, follow_up, **patch)
        rows.append({"pair": row["pair"], "arm": row["arm"], "expected_route": function,
                     "expected_value": join["answer"], "mode": mode, "variants": variants})
    return rows


def read_donor(root):
    with np.load(root / "diagnostic_donor.npz") as data:
        donor = dict(data)
    if root == QWEN:
        with np.load(root / "donor_keys.npz") as data:
            donor.update({length: data[f"{length}_slots"] for length in ("short", "long")})
    return donor


def evaluate_lfm(worker, train, test, donors, native, length):
    n = len(train)
    banks = {}
    for key, data in donors.items():
        a, b, v = data[length][:n], native[:n], data[length][n:]
        mapped = projected(a, b, v)
        banks[f"{key}_mapped"] = mapped
        banks[f"{key}_opposite"] = mapped[np.arange(len(test)) ^ 1]
        banks[f"{key}_shuffled"] = projected(a, b, v, shuffled=True)
    banks["self"] = native[n:]
    cases = []
    for i, row in enumerate(test):
        blank = build_code(row, blank=True)
        full = build_code(row, long=length == "long")
        for q in row["questions"]:
            variants = {
                "question_only": worker.score("", q["text"]),
                "blank_scaffold": worker.score(blank, q["text"]),
                "full_source": worker.score(full, q["text"]),
                "retrieved_source": worker.score(build_code(row, excerpt=q), q["text"]),
            }
            for key, bank in banks.items():
                variants[key] = worker.score(blank, q["text"], carrier="slots", patch=bank[i])
            cases.append({"pair": row["pair"], "arm": row["arm"], "length": length,
                          "query": q, "variants": variants})
    return cases


def target(root, model):
    worker = Worker(root, model)
    train, test, familiar = cases()
    target_short = capture(worker, train + test, "short")
    target_familiar = capture(worker, familiar, "short")
    qwen_donor = read_donor(QWEN)
    data = {"checkpoints": REVISIONS if root == LFM else QWEN35_REVISIONS,
            "qwen_donor": QWEN35_REVISIONS["0.8B"], "diagnostics": {}}
    if root == LFM:
        donors = {"lfm": read_donor(LFM), "qwen": qwen_donor}
        data["benchmark"] = evaluate_lfm(worker, train, test, donors, target_short, "short")
        print("LFM short benchmark complete", flush=True)
        for name, donor in donors.items():
            data["diagnostics"][name] = diagnose(worker, train, test, donor, target_short, target_familiar)
        print("LFM cross-file decomposition complete", flush=True)
        (root / "short_results.json").write_text(json.dumps(data, indent=2) + "\n")
        target_long = capture(worker, train + test, "long")
        data["benchmark"] += evaluate_lfm(worker, train, test, donors, target_long, "long")
        filename = "results_codebase_transfer_lfm.json"
    else:
        data["diagnostics"]["qwen"] = diagnose(worker, train, test, qwen_donor,
                                               target_short, target_familiar)
        filename = "results_codebase_transfer_qwen_diagnostic.json"
    data["peak_mlx_bytes"] = mx.get_peak_memory()
    (Path("outputs") / filename).write_text(json.dumps(data, indent=2) + "\n")
    print(f"Wrote {filename}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("qwen_source", "qwen_target", "lfm_source", "lfm_target"),
                        required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=LFM)
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    root = args.checkpoint_dir
    action, model = {
        "qwen_source": (source, "0.8B"), "qwen_target": (target, "2B"),
        "lfm_source": (source, "1.2B"), "lfm_target": (target, "2.6B"),
    }[args.stage]
    action(root, model)


if __name__ == "__main__":
    main()
