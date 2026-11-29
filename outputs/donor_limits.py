"""Scale an IHEval policy donor down to embeddings and up to its 8K input limit."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import repeat_kv, rotate_half

import iheval_policy_pilot as pilot
from transfer_generalization import WORK, encode_values, fit_map, model, tokenizer


NOISE = ("The archive contains meeting minutes and inventory reports. "
         "Staff record deliveries, plan office repairs, and file receipts.\n")
MODES = ("135m_short", "135m_2k", "135m_8k", "360m_8k", "embeddings")


def padded_prefix(t, values, length):
    short = pilot.prefix(values, full=True)
    if length is None:
        return encode_values(t, short, pilot.RULE)
    encode = lambda s: t.encode(s, add_special_tokens=False).ids
    header, records = short.split("\nEnglish code:", 1)
    suffix = "\nEnglish code:" + records
    head_ids, tail_ids = encode(header + "\n"), encode(suffix)
    noise_ids = encode(NOISE)
    count = length - len(head_ids) - len(tail_ids)
    assert count > 0
    filler = (noise_ids * (count // len(noise_ids) + 1))[:count]
    suffix_ids, suffix_slots = encode_values(t, suffix, pilot.RULE)
    assert suffix_ids == tail_ids
    start = len(head_ids) + count
    ids = head_ids + filler + tail_ids
    return ids, [start + slot for slot in suffix_slots]


@torch.inference_mode()
def selected_first_block(backbone, ids, slots):
    """Evaluate first-layer states only at selected queries, attending to the full prefix."""
    positions = torch.arange(len(ids))
    picked = torch.tensor(slots)
    residual = backbone.embed_tokens(torch.tensor(ids)[None, :])
    layer = backbone.layers[0]
    attention = layer.self_attn
    normalized = layer.input_layernorm(residual)
    cos, sin = backbone.rotary_emb(normalized, positions[None, :])

    def project(linear, hidden):
        return linear(hidden).view(1, hidden.shape[1], -1, attention.head_dim).transpose(1, 2)

    def rotate(x, c, s):
        return x * c[:, None, :, :] + rotate_half(x) * s[:, None, :, :]

    queries = rotate(project(attention.q_proj, normalized[:, picked]), cos[:, picked], sin[:, picked])
    keys = rotate(project(attention.k_proj, normalized), cos, sin)
    values = project(attention.v_proj, normalized)
    mask = positions[None, :] <= picked[:, None]
    attended = scaled_dot_product_attention(
        queries, repeat_kv(keys, attention.num_key_value_groups),
        repeat_kv(values, attention.num_key_value_groups), attn_mask=mask,
        scale=attention.scaling,
    )
    out = residual[:, picked] + attention.o_proj(attended.transpose(1, 2).reshape(1, len(slots), -1))
    return (out + layer.mlp(layer.post_attention_layernorm(out)))[0]


@torch.inference_mode()
def collect(directory, key):
    path = WORK / key
    t = Tokenizer.from_file(str(path / "tokenizer.json"))
    worker = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa").eval()
    backbone = worker.model
    order = (*pilot.TRAIN, *pilot.TEST)
    lengths = (None, 2048, 8192) if key == "smol135" else (None, 8192)
    results = {}
    for length in lengths:
        values = []
        for i in order if length is None else pilot.TEST:
            ids, slots = padded_prefix(t, pilot.POLICIES[i], length)
            assert len(slots) == 3
            assert [t.decode([ids[p]]).strip() for p in slots] == list(pilot.POLICIES[i])
            assert length is None or len(ids) == length
            assert len(ids) <= worker.config.max_position_embeddings
            states = selected_first_block(backbone, ids, slots)
            if length is None:
                observed = []
                with backbone.layers[0].register_forward_hook(lambda m, a, out: observed.append(out)):
                    backbone(torch.tensor(ids)[None, :], use_cache=False)
                torch.testing.assert_close(states, observed[0][0, slots], atol=1e-5, rtol=1e-4)
            print(f"{key}: {len(ids)} tokens, policy {i}", flush=True)
            values.append(states.numpy())
        tag = length or "short"
        np.save(directory / f"{key}_{tag}.npy", np.asarray(values))
        results[str(tag)] = len(ids)
    if key == "smol135":
        vectors = []
        for i in order:
            ids, slots = padded_prefix(t, pilot.POLICIES[i], None)
            vectors.append(backbone.embed_tokens(torch.tensor([ids[p] for p in slots])).numpy())
        np.save(directory / "embeddings.npy", np.asarray(vectors))
    (directory / f"{key}_lengths.json").write_text(json.dumps(results))


def score(directory):
    original = Path("work/iheval_policy_pilot")
    target = np.load(original / "qwen7_typed.npy")
    passages, digest = pilot.read_passages(original)
    t = tokenizer("qwen7")
    n = len(pilot.TRAIN)
    results = {}
    for mode in MODES:
        if mode == "embeddings":
            x = np.load(directory / "embeddings.npy")
            bank = fit_map(x, target, n)[n:]
        else:
            size, suffix = mode.split("_")
            key = "smol135" if size == "135m" else "smol"
            short = np.load(directory / f"{key}_short.npy")
            suffix = {"2k":2048,"8k":8192}.get(suffix, suffix)
            bank = (fit_map(short, target, n)[n:] if suffix == "short" else
                    fit_map(np.concatenate([short[:n], np.load(directory / f"{key}_{suffix}.npy")]), target, n)[n:])
        records = []
        for passage_id, lang, passage in passages:
            text = pilot.prefix(("unknown",) * 3) + pilot.query(passage)
            tokens, slots = encode_values(t, text, pilot.RULE)
            for arm, policy_id in enumerate(pilot.TEST):
                gold = pilot.POLICIES[policy_id][pilot.LANGUAGES.index(lang)]
                records.append((mode, passage_id, arm, gold, tokens, slots, bank[arm]))
        results[mode] = records

    jobs = [job for records in results.values() for job in records]
    labels = [t.encode("Code: " + v, add_special_tokens=False).ids[-1] for v in pilot.LABELS]
    predictions = {mode: [] for mode in MODES}
    for start in range(0, len(jobs), 36):
        batch = jobs[start:start+36]
        ids, slots, values = ([record[index] for record in batch] for index in (4, 5, 6))
        _, first, _ = model("qwen7").score(ids, slots, [[labels[0]]] * len(ids),
                                           patch_layer=0, replacements=values)
        for (mode, pid, arm, gold, ids, _, _), token in zip(batch, first):
            predictions[mode].append({"passage_id":pid,"arm":arm,"expected":gold,
                                      "greedy":t.decode([int(token)]).strip(),"recipient_tokens":len(ids)})
    metrics = {}
    for mode, rows in predictions.items():
        hits = [r["greedy"].casefold() == r["expected"] for r in rows]
        metrics[mode] = {"individual":sum(hits),"paired":sum(a and b for a,b in zip(hits[::2],hits[1::2]))}
    lengths = {m: json.loads((directory / f"{m}_lengths.json").read_text()) for m in ("smol135","smol")}
    payload = {"source_sha256":digest,"predictions":predictions,"summary":metrics,"donor_tokens":lengths}
    Path("outputs/results_donor_limits.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*")
    parser.add_argument("--stage", choices=("smol135", "smol", "score"))
    parser.add_argument("--checkpoint-dir", type=Path, default=WORK / "donor_limits")
    args = parser.parse_args()
    directory = args.checkpoint_dir
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage is None:
        import run_published_qwen_pair as runner

        runner.WORKER = Path(__file__).resolve()
        with (WORK / "qwen_pair_checkpoints/runner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for stage in args.stages or ("smol135", "smol", "score"):
                if fault := runner.run_stage(stage, directory, 75, bounded_prefix=True):
                    raise SystemExit(fault)
        return
    torch.set_num_threads(3)
    if args.stage == "score":
        score(directory)
    else:
        collect(directory, args.stage)


if __name__ == "__main__":
    main()
