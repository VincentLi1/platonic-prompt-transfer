"""Compare last-subject-token and full-span swaps on the same held-out Qwen pairs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch

import reproduce_platos_key as benchmark
from reproduce_published_qwen_pair import QuantizedDonor, QwenRecipient

ROOT = Path("work")
RESULTS = Path("outputs")
REPORT = RESULTS / "results_published_qwen_pair.json"


def read_checkpoint(path, layer=None):
    with np.load(path, allow_pickle=False) as data:
        return (data["indices"].tolist(), json.loads(data["tokens"].item()),
                None if layer is None else data[f"layer_{layer}"])


def subject_span(tokenizer, fact, ids):
    start = len(benchmark.TEMPLATES[fact.relation].split("{}")[0])
    stop = start + len(fact.subject)
    encoded = tokenizer.encode(fact.prompt, add_special_tokens=False)
    assert encoded.ids == ids
    return [i for i, (a, b) in enumerate(encoded.offsets) if a < stop and b > start]


def pack_spans(path, keys):
    np.savez(path, tokens=np.concatenate(keys), lengths=[len(x) for x in keys])


def read_spans(path):
    with np.load(path, allow_pickle=False) as data:
        return np.split(data["tokens"], np.cumsum(data["lengths"][:-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Stage names match the resource profiles of the guarded benchmark launcher.
    parser.add_argument("--stage", required=True, choices=("select", "donor", "fit", "evaluate"))
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.checkpoint_dir
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    if args.stage in ("select", "evaluate"):
        torch.mps.set_per_process_memory_fraction(0.15)
    report = json.loads(REPORT.read_text())
    direction = report["directions"][0]
    block_a, block_b = (direction[f"{role}_block_zero_indexed"] for role in ("donor", "recipient"))
    original = ROOT / "qwen_pair_checkpoints"
    rec_idx, (bp, _, ba), last_self = read_checkpoint(
        original / "recipient.npz", block_b if args.stage == "evaluate" else None,
    )
    don_idx, (ap, _, _), _ = read_checkpoint(original / "donor.npz")
    assert rec_idx == don_idx
    all_facts = benchmark.sample_facts(ROOT / "counterfact.json", 450, report["seed"])
    facts = [all_facts[i] for i in rec_idx]
    index = {f.case_id: i for i, f in enumerate(facts)}
    tokenizer_a = Tokenizer.from_file(str(ROOT / "qwen7_mlx/tokenizer.json"))
    tokenizer_b = Tokenizer.from_file(str(ROOT / "qwen15/tokenizer.json"))
    spans_a = [subject_span(tokenizer_a, fact, ids) for fact, ids in zip(facts, ap)]
    spans_b = [subject_span(tokenizer_b, fact, ids) for fact, ids in zip(facts, bp)]
    train = [index[i] for i in report["fit_case_ids"]
             if len(spans_a[index[i]]) == len(spans_b[index[i]]) > 1]
    records = direction["test_records"]
    test = []
    for row, record in enumerate(records):
        src, dst = (index[record[f"{role}_case_id"]] for role in ("donor", "recipient"))
        lengths = (len(spans_a[src]), len(spans_b[src]), len(spans_b[dst]), len(spans_a[dst]))
        if len(set(lengths)) == 1 and lengths[0] > 1:
            test.append((row, src, dst))
    kept = train + sorted({i for _, src, dst in test for i in (src, dst)})
    loc = {i: k for k, i in enumerate(kept)}
    assert train and test and len(test) % 2 == 0
    print(f"{args.stage}: {len(train)} fit subjects, {len(test)} matched held-out swaps", flush=True)

    if args.stage == "select":
        model = QwenRecipient(ROOT, report["batch_size"])
        _, _, cap = model.score(
            [bp[i] for i in kept], [spans_b[i] for i in kept], [ba[i] for i in kept],
            capture_layer=block_b,
        )
        pack_spans(out / "recipient_spans.npz", cap[block_b])
        return
    if args.stage == "donor":
        model = QuantizedDonor("qwen7_mlx", ROOT, "mps", report["batch_size"])
        model.mx.set_memory_limit(2 * 1024**3)
        pack_spans(out / "donor_spans.npz", model.capture_spans(
            [ap[i] for i in kept], [spans_a[i] for i in kept], block_a,
        ))
        return

    rec = read_spans(out / "recipient_spans.npz")
    if args.stage == "fit":
        don = read_spans(out / "donor_spans.npz")
        # Share an alignment across the earlier positions. Keep the original
        # last-token map and keys identical in both intervention conditions.
        x = np.concatenate([don[loc[i]][:-1] for i in train]).astype(np.float64)
        y = np.concatenate([rec[loc[i]][:-1] for i in train]).astype(np.float64)
        align = benchmark.alignment(x, y)
        aligned_earlier = align(np.concatenate([don[loc[src]][:-1] for _, src, _ in test]))
        lengths = np.array([len(spans_a[src]) - 1 for _, src, _ in test])
        print(f"Earlier-token map fit on {len(x)} matched token positions", flush=True)
        np.savez(out / "earlier_maps.npz", values=aligned_earlier.astype(np.float32),
                 lengths=lengths, training_tokens=len(x))
        return

    model = QwenRecipient(ROOT, report["batch_size"])
    rows, sources, destinations = map(list, zip(*test))
    with np.load(original / "test_maps.npz", allow_pickle=False) as data:
        last_cross = data["aligned"][rows]
    with np.load(out / "earlier_maps.npz", allow_pickle=False) as data:
        earlier = np.split(data["values"], np.cumsum(data["lengths"][:-1]))
        fit_tokens = int(data["training_tokens"])
    ps, spans = ([bp[i] for i in destinations], [spans_b[i] for i in destinations])
    targets, own = [ba[i] for i in sources], [ba[i] for i in destinations]
    def score(positions, keys, answers=targets):
        return model.score(ps, positions, answers, patch_layer=block_b, replacements=keys)[0]

    identity = score(spans, [rec[loc[i]] for i in destinations], own)
    assert identity.all(), f"Full-span identity preserved {int(identity.sum())}/{len(identity)}"
    last_pos = [span[-1] for span in spans]
    self_span = [np.concatenate((rec[loc[i]][:-1], last_self[i:i + 1])) for i in sources]
    cross_span = [np.concatenate((values, final[None])) for values, final in zip(earlier, last_cross)]
    outcomes = {}
    for name, positions, keys in (
        ("self_last", last_pos, last_self[sources]), ("self_full", spans, self_span),
        ("cross_last", last_pos, last_cross), ("cross_full", spans, cross_span),
    ):
        outcomes[name] = score(positions, keys)
        print(f"{name}: {int(outcomes[name].sum())}/{len(test)}", flush=True)
    for name, original_name in (("self_last", "self_swap"), ("cross_last", "aligned")):
        assert outcomes[name].tolist() == [records[i]["success"][original_name] for i in rows]
    payload = {
        "models": report["models"], "blocks_zero_indexed": [block_a, block_b],
        "training_subjects": len(train), "earlier_training_tokens": fit_tokens,
        "identity_correct": int(identity.sum()), "swaps": len(test),
        "accuracy": {k: {"correct": int(v.sum()), "rate": float(v.mean())} for k, v in outcomes.items()},
        "paired_full_minus_last": {
            k: benchmark.paired_delta(outcomes[f"{k}_full"], outcomes[f"{k}_last"], report["seed"])
            for k in ("self", "cross")
        },
        "records": [
            {"relation": facts[src].relation, "donor_subject": facts[src].subject,
             "recipient_subject": facts[dst].subject, "expected_donor_answer": facts[src].answer,
             "tokens": len(spans_b[dst]), "success": {k: bool(v[j]) for k, v in outcomes.items()}}
            for j, (_, src, dst) in enumerate(test)
        ],
    }
    (RESULTS / "results_subject_span_swap.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
