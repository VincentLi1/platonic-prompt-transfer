"""Score and capture Qwen MLX activations with one layer resident at a time."""
import numpy as np

import reproduce_platos_key as benchmark
from reproduce_published_qwen_pair import QuantizedDonor


class StreamedQuantizedQwen(QuantizedDonor):
    def __init__(self, directory, batch_size):
        super().__init__("qwen7_mlx", directory, "mps", batch_size)
        self.weight_file = directory / self.key / "model.safetensors"
        self.mx.set_memory_limit(2 * 1024**3)

    def activate(self, module, prefix):
        from mlx.utils import tree_flatten, tree_unflatten
        from safetensors import safe_open

        names = [k for k, _ in tree_flatten(module.parameters())]
        with safe_open(self.weight_file, framework="numpy") as weights:
            module.update(tree_unflatten([(k, self.mx.array(weights.get_tensor(prefix + k))) for k in names]))
            self.mx.eval(module.parameters())

    def score(self, prompts, subjects, answers, *, candidate_ids=None, capture_layers=(), capture_only=False,
              patch_layer=None, replacements=None):
        from mlx_lm.models.base import create_attention_mask

        if (patch_layer is None) != (replacements is None):
            raise ValueError("A patch layer and its replacements must be supplied together")
        if replacements is not None and len(replacements) != len(prompts):
            raise ValueError("Every patched prompt must have a replacement")
        mx = self.mx
        batches = []
        backbone = self.model.model
        embedding = backbone.embed_tokens
        self.activate(embedding, "model.embed_tokens.")
        for start in range(0, len(prompts), self.batch_size):
            end = start + self.batch_size
            ids, rows, cols = benchmark.token_batch(prompts[start:end], answers[start:end])
            batches.append((np.array(embedding(mx.array(ids))), rows, cols, answers[start:end],
                            subjects[start:end]))
        if self.model.args.tie_word_embeddings:
            raise ValueError("This streamed donor expects a separate vocabulary head")
        del backbone.embed_tokens, embedding
        mx.clear_cache()
        captured = {layer: [] for layer in capture_layers}
        for layer in range(len(backbone.layers)):
            block = backbone.layers[layer]
            self.activate(block, f"model.layers.{layer}.")
            for b, (state, rows, cols, expected, spans) in enumerate(batches):
                hidden = mx.array(state)
                hidden = np.array(block(hidden, mask=create_attention_mask(hidden)))
                if layer == patch_layer:
                    start = b * self.batch_size
                    for row, (span, values) in enumerate(zip(spans, replacements[start:start+len(spans)])):
                        hidden[row, span] = values
                batches[b] = (hidden, rows, cols, expected, spans)
                if layer in captured:
                    captured[layer].extend([hidden[i, span].copy() for i, span in enumerate(spans)])
            backbone.layers[layer] = None
            del block
            mx.clear_cache()
            if capture_only and layer == max(capture_layers):
                return None, None, captured
        self.activate(backbone.norm, "model.norm.")
        self.activate(self.model.lm_head, "lm_head.")
        outcomes, first, candidate_scores = [], [], []
        for state, rows, cols, expected, _ in batches:
            logits = self.model.lm_head(backbone.norm(mx.array(state))[mx.array(rows), mx.array(cols)])
            benchmark.collect_greedy(logits.argmax(axis=-1).tolist(), expected, outcomes, first)
            if candidate_ids is not None:
                z = logits.astype(mx.float32)
                candidate_scores.append(np.array(z[:, mx.array(candidate_ids)] -
                                                 mx.logsumexp(z, axis=-1, keepdims=True)))
        if candidate_scores:
            captured["candidate_log_probs"] = np.concatenate(candidate_scores)
        print(f"Peak MLX allocation {mx.get_peak_memory() / 1024**3:.2f} GiB", flush=True)
        return np.array(outcomes), np.array(first), captured
