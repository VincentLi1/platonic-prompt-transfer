"""Stream the original MORENA and LFM3 blocks for low-memory activation experiments."""
import importlib.util
import json
import sys

import torch

from reproduce_published_qwen_pair import QwenRecipient


class StreamedRecentModel(QwenRecipient):
    def __init__(self, key, directory, batch_size):
        self.key = key
        self.device = "mps"
        self.dtype = torch.float16
        self.batch_size = batch_size
        path = directory/key
        self.weights = path/"model.safetensors"
        if key=="morena":
            spec = importlib.util.spec_from_file_location("morena_stream_impl", path/"modeling_morena.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            self.native = module
            self.config = module.ModelConfig(**json.loads((path/"config.json").read_text())["model"])
            assert self.config.tie_embeddings
            self.depth = self.config.n_layer
            self.embedding_key = "embed.weight"
        elif key=="lfm":
            from transformers import AutoConfig
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            self.config = AutoConfig.from_pretrained(path, trust_remote_code=True)
            self.config._attn_implementation = "sdpa"
            cls = get_class_from_dynamic_module("modeling_lfm3.Lfm3ForCausalLM", str(path))
            self.native = sys.modules[cls.__module__]
            assert self.config.tie_word_embeddings
            self.depth = self.config.num_hidden_layers
        else:
            raise ValueError(f"Unsupported checkpoint: {key}")

    def decoder_block(self, index):
        with torch.device("meta"):
            if self.key=="morena":
                block = self.native.Block(self.config, "sdpa")
                prefix = f"layers.{index}."
            else:
                block = self.native.Lfm3DecoderLayer(self.config, index)
                prefix = f"model.layers.{index}."
        block.load_state_dict(self.load_weights(block.state_dict(), prefix), assign=True)
        return block.eval()

    def position_encoder(self):
        if self.key=="morena":
            def encode_morena(hidden):
                b,w = hidden.shape[:2]
                positions = torch.arange(w, device=self.device).expand(b,w).reshape(-1)
                cos,sin = self.native.rope_cos_sin(positions, self.config.d_model//self.config.n_head,
                                                    self.config.rope_theta, hidden.dtype)
                return cos,sin,w
            return encode_morena
        rotary = self.native.Lfm3RotaryEmbedding(self.config).to(self.device)

        def encode_lfm(hidden):
            pos = torch.arange(hidden.shape[1],device=self.device).unsqueeze(0)
            masks = self.native.create_masks_by_layer_type(self.config, hidden, None, None, pos)
            enc = {k:rotary(hidden, position_ids=pos, layer_type=k) for k in rotary.layer_types}
            return pos,masks,enc
        return encode_lfm

    def apply_block(self, block, index, hidden, positions):
        if self.key=="morena":
            cos,sin,width = positions
            return block(hidden, cos, sin, None, width, None)
        pos,masks,enc = positions
        kind = self.config.layer_types[index]
        return block(hidden, attention_mask=masks[kind], position_embeddings=enc.get(kind),
                     position_ids=pos, past_key_values=None, seq_idx=None)

    def output_norm(self):
        if self.key=="morena":
            module = self.native.RMSNorm(self.config.d_model,self.config.norm_eps)
            prefix = "norm."
        else:
            module = self.native.Lfm3RMSNorm(self.config.hidden_size,eps=self.config.norm_eps)
            prefix = "model.embedding_norm."
        module.load_state_dict(self.load_weights(("weight",),prefix),assign=True)
        return module
