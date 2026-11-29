"""Compare Qwen2.5-7B → Qwen2.5-1.5B to the published direction.

The 7B base donor uses a pinned 4-bit MLX conversion (about 4.3 GB).
On Apple silicon this runner uses mlx 0.32.5 and mlx-lm 0.32.2 in
addition to the common benchmark dependencies.

Use run_published_qwen_pair.py to run one stage per process under the memory guard.
The stages are recipient, donor, fit, select, controls, and evaluate.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import reproduce_platos_key as benchmark
from reproduce_cheng_smallest import StudyModel, MODELS as SMALLEST_MODELS

MODELS = {
    "qwen7_mlx": ("mlx-community/Qwen2.5-7B-4bit", "fd815ff0a73b38d0fb29c00a57cca80fe778462c"),
    "qwen15": SMALLEST_MODELS["qwen15"],
}

@dataclass
class ScoreBatch:
    ids: list
    rows: list
    columns: list
    answers: list
    subjects: list
    start: int
    hidden: torch.Tensor | None = None


class QwenRecipient(benchmark.Model):
    """Run the original FP16 Qwen blocks with only one block loaded at a time."""

    embedding_key = "model.embed_tokens.weight"

    def __init__(self, directory, batch_size):
        from transformers import Qwen2Config

        self.key = "qwen15"
        self.device = "mps"
        self.dtype = torch.float16
        self.batch_size = batch_size
        path = directory / self.key
        self.weights = path / "model.safetensors"
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.config = Qwen2Config.from_pretrained(path, attn_implementation="sdpa")
        if not self.config.tie_word_embeddings or set(self.config.layer_types) != {"full_attention"}:
            raise ValueError("Streamed scoring requires the tied-embedding, full-attention Qwen checkpoint")
        self.depth = self.config.num_hidden_layers

    def load_weights(self, names, prefix=""):
        from safetensors import safe_open

        # Close each mapping before the next block to release its CPU pages.
        with safe_open(self.weights, framework="pt", device="cpu") as weights:
            tensors = {
                name: weights.get_tensor(prefix + name).to(device=self.device, dtype=self.dtype)
                for name in names
            }
            torch.mps.synchronize()
            return tensors

    def position_encoder(self):
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

        rotary = Qwen2RotaryEmbedding(self.config, device=self.device)

        def encode(hidden):
            from transformers.masking_utils import create_causal_mask

            cache = torch.arange(hidden.shape[1], device=self.device)
            pos = cache.unsqueeze(0)
            mask = create_causal_mask(self.config, hidden, None, cache, None, pos)
            return {"attention_mask": mask, "position_ids": pos, "cache_position": cache,
                    "position_embeddings": rotary(hidden, pos)}
        return encode

    def decoder_block(self, index):
        from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

        with torch.device("meta"):
            block = Qwen2DecoderLayer(self.config, index).eval()
        block.load_state_dict(self.load_weights(block.state_dict(), f"model.layers.{index}."), assign=True)
        return block

    def apply_block(self, block, index, hidden, positions):
        return block(hidden, use_cache=False, **positions)

    def output_norm(self):
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

        norm = Qwen2RMSNorm(self.config.hidden_size, self.config.rms_norm_eps)
        norm.load_state_dict(self.load_weights(("weight",), "model.norm."), assign=True)
        return norm

    @torch.inference_mode()
    def score(self, prompts, subjects, answers, *, patch_layer=None, replacements=None, capture_layer=None,
              candidate_ids=None, capture_only=True):
        from safetensors import safe_open

        batches = []
        for start in range(0, len(prompts), self.batch_size):
            end = min(start + self.batch_size, len(prompts))
            ids, rows, columns = benchmark.token_batch(prompts[start:end], answers[start:end])
            batches.append(ScoreBatch(ids, rows, columns, answers[start:end], subjects[start:end], start))

        outcomes, first_tokens = [], []
        capture_layers = (capture_layer,) if isinstance(capture_layer, int) else tuple(capture_layer or ())
        captured = {}
        # Read only the rows used in these batches from the memory-mapped table.
        with safe_open(self.weights, framework="pt", device="cpu") as weights:
            embedding = weights.get_tensor(self.embedding_key)
            for batch in batches:
                ids = torch.tensor(batch.ids)
                batch.hidden = torch.nn.functional.embedding(ids, embedding).to(self.dtype)
            del embedding
        torch.mps.empty_cache()

        encode_positions = self.position_encoder()
        positions = {}
        for index in range(self.depth):
            block = self.decoder_block(index)
            for batch in batches:
                hidden = batch.hidden.to(self.device)
                shape = tuple(hidden.shape[:2])
                if shape not in positions:
                    positions[shape] = encode_positions(hidden)
                hidden = self.apply_block(block, index, hidden, positions[shape])
                if index == patch_layer:
                    end = batch.start + len(batch.subjects)
                    patch = replacements[batch.start:end]
                    if isinstance(batch.subjects[0], (list, tuple)):
                        rows = [row for row, subject in enumerate(batch.subjects) for _ in subject]
                        columns = [pos for subject in batch.subjects for pos in subject]
                        hidden[rows, columns] = torch.as_tensor(np.concatenate(patch), dtype=self.dtype,
                                                                device=self.device)
                    else:
                        hidden[torch.arange(len(batch.subjects), device=self.device), batch.subjects] = (
                            torch.as_tensor(patch, dtype=self.dtype, device=self.device)
                        )
                batch.hidden = hidden.cpu()
            del block
            torch.mps.empty_cache()
            if index in capture_layers:
                captured[index] = [batch.hidden[row, subject].numpy().copy()
                                   for batch in batches for row, subject in enumerate(batch.subjects)]
                if capture_only and index == max(capture_layers):
                    return None, None, captured

        norm = self.output_norm()
        head = self.load_weights((self.embedding_key,))[self.embedding_key]
        candidate_scores = []
        for batch in batches:
            hidden = norm(batch.hidden.to(self.device))[batch.rows, batch.columns]
            logits = torch.nn.functional.linear(hidden, head)
            greedy = logits.argmax(dim=-1).tolist()
            if candidate_ids is not None:
                if any(len(answer) != 1 for answer in batch.answers):
                    raise ValueError("Candidate scoring expects one-token answers")
                candidate_scores.append(logits.float().log_softmax(dim=-1)[:, candidate_ids].cpu().numpy())
            benchmark.collect_greedy(greedy, batch.answers, outcomes, first_tokens)
        extras = {"candidate_log_probs": np.concatenate(candidate_scores)} if candidate_scores else {}
        extras.update(captured)
        return np.array(outcomes), np.array(first_tokens), extras


class QuantizedDonor(benchmark.Model):
    length_bucket_screening = True

    def __init__(self, key, directory, device, batch_size):
        import mlx.core as mx
        from mlx_lm.utils import load_model

        self.mx = mx
        self.key = key
        self.batch_size = batch_size
        self.device = device
        if device == "cpu":
            mx.set_default_device(mx.cpu)
        mx.set_cache_limit(128 * 1024**2)
        mx.set_memory_limit(5 * 1024**3)
        path = directory / key
        if not (path / "model.safetensors").exists():
            repo, revision = MODELS[key]
            snapshot_download(repo, revision=revision, local_dir=path,
                              allow_patterns=["*.json", "model.safetensors", "merges.txt"])
        self.model, _ = load_model(path, lazy=True)
        self.tokenizer = AutoTokenizer.from_pretrained(str(path))
        depth = len(self.model.layers)
        self.layers = tuple(round(depth * fraction) - 1 for fraction in benchmark.LAYER_FRACTIONS)

    def capture_spans(self, prompts, spans, layer):
        from mlx_lm.models.base import create_attention_mask

        mx = self.mx
        backbone = self.model.model
        backbone.layers = backbone.layers[:layer + 1]
        if not self.model.args.tie_word_embeddings:
            del self.model.lm_head
        captured = []
        for start in range(0, len(prompts), self.batch_size):
            prompts_batch = prompts[start:start + self.batch_size]
            width = max(map(len, prompts_batch))
            ids = mx.array([prompt + [0] * (width - len(prompt)) for prompt in prompts_batch])
            hidden = backbone.embed_tokens(ids)
            mask = create_attention_mask(hidden)
            for block in backbone.layers:
                hidden = block(hidden, mask=mask)
            spans_batch = spans[start:start + len(prompts_batch)]
            rows = [row for row, span in enumerate(spans_batch) for _ in span]
            columns = [pos for span in spans_batch for pos in span]
            keys = np.array(hidden[mx.array(rows), mx.array(columns)].astype(mx.float32))
            captured.extend(np.split(keys, np.cumsum([len(span) for span in spans_batch[:-1]])))
        print(f"Captured {len(captured)} donor spans; peak MLX allocation "
              f"{mx.get_peak_memory() / 1024**3:.2f} GiB", flush=True)
        return captured

    def forward_batch(self, ids, subjects, rows, columns, capture):
        from mlx_lm.models.base import create_attention_mask

        mx = self.mx
        backbone = self.model.model
        hidden = backbone.embed_tokens(ids)
        mask = create_attention_mask(hidden)
        captured = {}
        batch_rows = mx.arange(ids.shape[0])
        for index, block in enumerate(self.model.layers):
            hidden = block(hidden, mask=mask)
            if capture and index in self.layers:
                captured[index] = hidden[batch_rows, subjects].astype(mx.float32)
        # Apply the original head only at the positions needed for scoring.
        selected = backbone.norm(hidden)[rows, columns]
        head = backbone.embed_tokens.as_linear if self.model.args.tie_word_embeddings else self.model.lm_head
        return head(selected), captured

    def score(self, prompts, subjects, answers, *, capture=False, candidate_ids=None):
        mx = self.mx
        outcomes, first_tokens = [], []
        captures = {layer: [] for layer in self.layers}
        candidate_scores = []
        for start in range(0, len(prompts), self.batch_size):
            end = min(start + self.batch_size, len(prompts))
            batch_answers = answers[start:end]
            ids, rows, columns = benchmark.token_batch(prompts[start:end], batch_answers)
            logits, captured = self.forward_batch(
                mx.array(ids), mx.array(subjects[start:end]), mx.array(rows), mx.array(columns), capture,
            )
            greedy = logits.argmax(axis=-1)
            if candidate_ids is not None:
                if any(len(answer) != 1 for answer in batch_answers):
                    raise ValueError("Candidate scoring expects one-token answers")
                float_logits = logits.astype(mx.float32)
                log_probs = float_logits[:, mx.array(candidate_ids)] - mx.logsumexp(
                    float_logits, axis=-1, keepdims=True,
                )
                mx.eval(log_probs)
                candidate_scores.append(np.array(log_probs))
            mx.eval(greedy, *captured.values())
            benchmark.collect_greedy(greedy.tolist(), batch_answers, outcomes, first_tokens)
            for layer, state in captured.items():
                captures[layer].append(np.array(state))
            if end == len(prompts) or end % (self.batch_size * 25) == 0:
                peak = mx.get_peak_memory() / 1024**3
                print(f"  Donor screening {end}/{len(prompts)} prompts, peak MLX allocation {peak:.2f} GiB",
                      flush=True)
        states = {layer: np.concatenate(values) for layer, values in captures.items()} if capture else {}
        if candidate_scores:
            states["candidate_log_probs"] = np.concatenate(candidate_scores)
        return np.array(outcomes), np.array(first_tokens), states

def save_screen(path, model, indices, signature):
    data = {
        "signature": signature,
        "indices": indices,
        "recalled": model.recalled,
        "tokens": json.dumps([model.prompts, model.positions, model.answers]),
        "layers": model.layers,
        **{f"layer_{layer}": states for layer, states in model.states.items()},
    }
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, **data)
    temp.replace(path)


def load_screen(path, signature, model, *, with_states=True):
    with np.load(path, allow_pickle=False) as data:
        if data["signature"].item() != signature:
            raise ValueError(f"Screening checkpoint settings differ: {path}")
        model.prompts, model.positions, model.answers = json.loads(data["tokens"].item())
        model.recalled = data["recalled"]
        model.layers = tuple(map(int, data["layers"]))
        if with_states:
            model.states = {layer: data[f"layer_{layer}"] for layer in model.layers}
        return data["indices"].tolist()

def save_maps(path, signature, maps):
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, signature=signature, **maps)
    temp.replace(path)


def load_maps(path, signature):
    maps = np.load(path, allow_pickle=False)
    if maps["signature"].item() != signature:
        maps.close()
        raise ValueError(f"Mapped states use different settings: {path}")
    return maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("recipient", "donor", "fit", "select", "controls", "evaluate"))
    parser.add_argument("--data", type=Path, default=Path("work/counterfact.json"))
    parser.add_argument("--model-dir", type=Path, default=Path("work"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("work/qwen_pair_checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("outputs/results_published_qwen_pair.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cap-per-relation", type=int, default=450)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.stage in ("recipient", "select", "evaluate"):
        torch.mps.set_per_process_memory_fraction(0.50 if args.stage == "recipient" else 0.15)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    recipient_file = args.checkpoint_dir / "recipient.npz"
    donor_file = args.checkpoint_dir / "donor.npz"
    validation_file = args.checkpoint_dir / "validation_maps.npz"
    selection_file = args.checkpoint_dir / "selection.json"
    test_file = args.checkpoint_dir / "test_maps.npz"
    signature = json.dumps({
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "seed": args.seed, "batch_size": args.batch_size, "cap_per_relation": args.cap_per_relation,
        "models": MODELS, "layer_fractions": benchmark.LAYER_FRACTIONS,
    }, sort_keys=True)
    pool = benchmark.sample_facts(args.data, args.cap_per_relation, args.seed)
    if args.stage == "recipient":
        print(f"Screening {len(pool)} CounterFact facts with Qwen2.5-1.5B", flush=True)
        recipient = StudyModel("qwen15", args.model_dir, "mps", args.batch_size)
        recipient.screen(pool)
        indices = np.flatnonzero(recipient.recalled).tolist()
        recipient.restrict_screen(indices)
        save_screen(recipient_file, recipient, indices, signature)
        return

    # The donor only needs to see facts the recipient recalled.
    with np.load(recipient_file, allow_pickle=False) as data:
        if data["signature"].item() != signature:
            raise ValueError(f"Screening checkpoint settings differ: {recipient_file}")
        indices = data["indices"].tolist()
    facts = [pool[i] for i in indices]
    if args.stage == "donor":
        print(f"Screening {len(facts)} recipient-recalled facts with Qwen2.5-7B", flush=True)
        donor = QuantizedDonor("qwen7_mlx", args.model_dir, "mps", args.batch_size)
        donor.screen(facts)
        save_screen(donor_file, donor, indices, signature)
        return

    with_model = args.stage in ("select", "evaluate")
    recipient = (QwenRecipient(args.model_dir, args.batch_size)
                 if with_model else SimpleNamespace(key="qwen15"))
    fit_maps = args.stage in ("fit", "controls")
    donor = SimpleNamespace(key="qwen7_mlx")
    if load_screen(donor_file, signature, donor, with_states=fit_maps) != indices:
        raise ValueError("Donor and recipient screening indices differ")
    load_screen(recipient_file, signature, recipient, with_states=fit_maps or args.stage == "evaluate")
    splits = defaultdict(list)
    reserved = {"france", "germany"}
    for i in np.flatnonzero(donor.recalled & recipient.recalled).tolist():
        if benchmark.normalize(facts[i].subject) not in reserved:
            splits[benchmark.subject_split(facts[i].subject, args.seed)].append(i)
    validation = benchmark.make_swaps(facts, splits["validation"], (donor, recipient), args.seed + 1)
    test = benchmark.make_swaps(facts, splits["test"], (donor, recipient), args.seed + 2)
    split_counts = {key: len(value) for key, value in splits.items()}
    print(f"Joint recall by split: {split_counts}; "
          f"{len(validation)} validation and {len(test)} test swaps", flush=True)
    if len(splits["train"]) < 2 or not validation or not test:
        raise RuntimeError("Insufficient jointly recalled facts")

    if args.stage == "fit":
        validation_sources = [source for source, _ in validation]
        maps = {}
        for source_layer in donor.layers:
            source = donor.states[source_layer][splits["train"]].astype(np.float64)
            for target_layer in recipient.layers:
                target = recipient.states[target_layer][splits["train"]].astype(np.float64)
                mapper = benchmark.alignment(source, target)
                maps[f"{source_layer}_{target_layer}"] = mapper(donor.states[source_layer][validation_sources])
                print(f"  Fitted validation map {len(maps)}/{len(donor.layers) * len(recipient.layers)}",
                      flush=True)
        save_maps(validation_file, signature, maps)
        return

    if args.stage == "select":
        with load_maps(validation_file, signature) as maps:
            selection = benchmark.select_blocks(donor, recipient, splits["train"], validation, maps)
        temp = selection_file.with_suffix(".partial.json")
        temp.write_text(json.dumps({"signature": signature, "selection": selection}))
        temp.replace(selection_file)
        return

    record = json.loads(selection_file.read_text())
    if record["signature"] != signature:
        raise ValueError("Layer selection uses different settings")
    selection = record["selection"]
    if args.stage == "controls":
        _, source_layer, target_layer = max(selection, key=lambda item: item[0])
        _, maps = benchmark.test_alignments(donor, recipient, splits["train"], test, source_layer,
                                           target_layer, args.seed + 3)
        save_maps(test_file, signature, maps)
        return

    with load_maps(test_file, signature) as maps:
        aligned = {name: maps[name] for name in ("aligned", "shuffled_alignment", "random_rotation")}
    result = benchmark.score_direction(donor, recipient, validation, test, facts, args.seed + 3,
                                       selection, aligned, diagnostics=True)
    report = {
        "models": MODELS, "device": {"qwen15": "mps", "qwen7_mlx": "mlx-metal"},
        "recipient_evaluation": "FP16 weights streamed by layer",
        "seed": args.seed, "batch_size": args.batch_size,
        "sampled_facts": len(pool), "sample_counts_by_relation": dict(Counter(f.relation for f in pool)),
        "screened_by_model": {"qwen15": len(pool), "qwen7_mlx": len(facts)},
        "recalled_by_model": {"qwen15": len(facts), "qwen7_mlx": int(donor.recalled.sum())},
        "joint_recall_by_split": split_counts,
        "fit_case_ids": [facts[i].case_id for i in splits["train"]],
        "validation_case_pairs": [[facts[a].case_id, facts[b].case_id] for a, b in validation],
        "directions": [result],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".partial.json")
    temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
