"""Run the CounterFact replication with September and October 2026 base models.

Uses transformers 5.24.1 for the published LFM3 implementation. Other
dependencies and the CounterFact input are documented in reproduce_platos_key.py.
"""
import importlib.util
import json
import sys

from huggingface_hub import snapshot_download
from safetensors.torch import load_file
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from reproduce_platos_key import Fact, LAYER_FRACTIONS, Model, main

MODELS = {
    "morena": ("vamboai/morena-1.5b-base", "52276f457fb74a545ffc47dd5c6f928c892a10b7"),
    "lfm": ("LiquidAI/LFM3-1.7B-Base", "7bca5038823c0d0f14efe06439109354a10e014c"),
}


class RecentModel(Model):
    def __init__(self, key, directory, device, batch_size):
        self.key = key
        self.device = device
        self.batch_size = batch_size
        self.dtype = torch.float16 if device == "mps" else torch.float32
        path = directory / key
        if not (path / "model.safetensors").exists():
            repo, revision = MODELS[key]
            path.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo, revision=revision, local_dir=path,
                allow_patterns=["config.json", "model.safetensors", "*token*.json", "*lfm3*.py",
                                "modeling_morena.py"],
            )

        self.tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=(key == "lfm"))
        if key == "morena":
            spec = importlib.util.spec_from_file_location("modeling_morena", path / "modeling_morena.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            config = module.ModelConfig(**json.loads((path / "config.json").read_text())["model"])
            with torch.device("meta"):
                self.model = module.Transformer(config, "sdpa")
            self.model.load_state_dict(load_file(path / "model.safetensors"), strict=True, assign=True)
            self.blocks = self.model.layers
            self.rope_cos_sin = module.rope_cos_sin
            # Vambo's reference implementation begins each document with EOS.
            self.prefix_ids = (self.tokenizer.eos_token_id,)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(path), dtype=self.dtype, trust_remote_code=True,
            )
            self.blocks = self.model.model.layers
        self.model.eval().to(device=device, dtype=self.dtype)
        self.layers = tuple(round(len(self.blocks) * fraction) - 1 for fraction in LAYER_FRACTIONS)

    def hidden_states(self, ids):
        if self.key != "morena":
            return super().hidden_states(ids)
        # Vambo's forward computes logits at every position. Keep its identical
        # backbone and defer the vocabulary projection until positions are selected.
        model = self.model
        hidden = model.embed(ids)
        positions = torch.arange(ids.shape[1], device=ids.device).expand_as(ids).reshape(-1)
        cos, sin = self.rope_cos_sin(
            positions, model.cfg.d_model // model.cfg.n_head, model.cfg.rope_theta, hidden.dtype,
        )
        for block in self.blocks:
            hidden = block(hidden, cos, sin, None, ids.shape[1], None)
        return model.norm(hidden)

    def logits(self, hidden):
        if self.key != "morena":
            return super().logits(hidden)
        return torch.nn.functional.linear(hidden, self.model.embed.weight)


def greedy(model, ids, position, *, layer=None, replacement=None, steps=5):
    continuation = []
    for _ in range(steps):
        # Only the argmax is used. The dummy one-token answer never enters the model.
        _, first, _ = model.score(
            [ids + continuation], [position], [[0]], patch_layer=layer, replacements=replacement,
        )
        continuation.append(int(first[0]))
        if first[0] == model.tokenizer.eos_token_id:
            break
    return continuation, model.tokenizer.decode(continuation, skip_special_tokens=True)


def replay(donor, recipient, a, b, mapper, source, target):
    donor_ids, donor_pos = donor.encode(source)
    recipient_ids, recipient_pos = recipient.encode(target)
    _, _, state = donor.score([donor_ids], [donor_pos], [[0]], capture=True)
    _, donor_text = greedy(donor, donor_ids, donor_pos)
    clean_ids, clean = greedy(recipient, recipient_ids, recipient_pos)
    patched_ids, patched = greedy(
        recipient, recipient_ids, recipient_pos, layer=b, replacement=mapper(state[a]),
    )
    own = recipient.answer_tokens(target.prompt, target.answer, recipient_ids)
    intended = recipient.answer_tokens(target.prompt, source.answer, recipient_ids)
    return {
        "donor_prompt": source.prompt, "donor_continuation": donor_text, "donor_case_id": source.case_id,
        "recipient_prompt": target.prompt, "recipient_case_id": target.case_id,
        "recipient_expected_answer": target.answer, "donor_expected_answer": source.answer,
        "unpatched_continuation": clean, "aligned_continuation": patched,
        "unpatched_recalled": clean_ids[:len(own)] == own,
        "aligned_transferred": patched_ids[:len(intended)] == intended,
    }


def examples(donor, recipient, a, b, mapper, facts, test, outcomes):
    france = Fact(-1, "P36", "France", "Paris")
    germany = Fact(-1, "P36", "Germany", "Berlin")
    result = {"writeup_example": replay(donor, recipient, a, b, mapper, france, germany)}
    priority = {"P36": 0, "P17": 1, "P30": 2}
    wins = [pair for pair, success in zip(test, outcomes) if success]
    for source, target in sorted(wins, key=lambda pair: priority.get(facts[pair[0]].relation, 3)):
        sample = replay(donor, recipient, a, b, mapper, facts[source], facts[target])
        if sample["unpatched_recalled"] and sample["aligned_transferred"]:
            result["counterfact_example"] = sample
            break
    print(f"  Greedy examples: {result}", flush=True)
    return result


if __name__ == "__main__":
    main(
        model_specs=MODELS, model_class=RecentModel, default_output="outputs/results_recent.json",
        example=examples, reserved_subjects=("france", "germany"),
    )
