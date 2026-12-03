"""Compare known-target steering at Qwen3-VL vision patches and the answer token."""
import argparse
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
import numpy as np
from PIL import Image

from jspace_qwen_vl import ROOT, PHOTOS, Runner, examples, fit_map, load_json, numpy, save

DEPTH = 1
STRENGTHS = (0.08, 0.25, 0.65)
PAIRS = ((291, 386), (466, 779), (817, 625))


def question(side):
    return f"What is the main object or animal in the {side} half of the image? Answer in one word."


class VisualSite:
    def __init__(self, runner):
        self.r = runner

    def prepare(self, image, side):
        from mlx_vlm import apply_chat_template
        from mlx_vlm.utils import prepare_inputs
        r = self.r
        text = apply_chat_template(r.processor, r.model.config, question(side), num_images=1)
        data = prepare_inputs(r.processor, images=[image], prompts=text,
                              image_token_index=r.model.config.image_token_index, return_tensors="mlx")
        ids = data["input_ids"]
        grid = data["image_grid_thw"]
        tower = r.model.vision_tower
        merger = tower.merger
        tower.merger = nn.Identity()
        try:
            patches, deep = tower(data["pixel_values"].astype(tower.patch_embed.proj.weight.dtype), grid)
            mx.eval(patches, deep)
        finally:
            tower.merger = merger
        base = r.decoder.embed_tokens(ids)
        positions = np.flatnonzero(np.asarray(ids[0]) == r.model.config.image_token_index)
        assert np.all(np.diff(positions) == 1)
        lo, hi = int(positions[0]), int(positions[-1]) + 1
        visual = ids == r.model.config.image_token_index
        stack = r.model._merge_deepstack_features(ids, deep, None)
        pos, _ = r.lm.get_rope_index(ids, grid)
        rotary = r.layers[0].self_attn.rotary_emb
        rope = None if rotary.fused_apply else rotary(base, pos)
        mask = create_attention_mask(base, None)
        extra = (pos, rope)
        hh, ww = [int(n) for n in np.asarray(grid)[0, 1:]]
        cols = np.broadcast_to(np.arange(ww)[None], (hh, ww)).reshape(hh//2, 2, ww//2, 2)
        cols = cols.transpose(0, 2, 1, 3).reshape(-1)
        left = mx.array((cols < ww//2)[:, None])

        def prefill(patch_state):
            merged = merger(patch_state)[None]
            h = mx.concatenate([base[:, :lo], merged, base[:, hi:]], axis=1)
            return r.advance(h, mask, extra, stop=r.depths[DEPTH], deep=stack, visual=visual)

        def score(h):
            hidden = r.advance(h, mask, extra, start=r.depths[DEPTH])
            return r.head(r.decoder.norm(hidden[:, -1:, :]))[0, -1].astype(mx.float32)

        return patches, left, prefill, score


def canvas(image):
    both = Image.new("RGB", (224, 224), (128, 128, 128))
    tile = image.convert("RGB").resize((112, 112))
    both.paste(tile, (0, 56))
    both.paste(tile, (112, 56))
    return both


def vector(value):
    on_cpu = numpy(value)
    return on_cpu / max(np.linalg.norm(on_cpu), 1e-10)


def lens(site, prepared, tokens):
    patches, _, prefill, score = prepared
    initial = prefill(patches)
    mx.eval(initial)
    last = initial[0, -1]
    left = initial[:, :-1]
    vrows, trows = [], []
    for token in tokens:
        visual = mx.grad(lambda p: score(prefill(p))[token])(patches)
        spoken = mx.grad(lambda w: score(mx.concatenate([left, w[None, None]], axis=1))[token])(last)
        mx.eval(visual, spoken)
        vrows.append(numpy(visual.mean(0)).copy())
        trows.append(numpy(spoken).copy())
    return np.stack(vrows), np.stack(trows)


def run(root):
    runner = Runner(root / "2b", vision=True)
    site = VisualSite(runner)
    raw = load_json(root.parent / "concepts.json")
    pythia = np.load(root.parent / "lm_mid.npy").mean(0)
    names = tuple(PHOTOS.values())
    train = [(i, row["word"]) for i, row in enumerate(raw[:160])
             if row["id"] not in PHOTOS and row["word"] not in names
             and len(runner.tokenizer.encode(row["word"], add_special_tokens=False)) == 1][:24]
    anchor_ids = [i for i, _ in train]
    tokens = [runner.tokenizer.encode(word, add_special_tokens=False)[0] for _, word in train]
    tokens += [runner.word_tokens(w)[0] for w in names]
    reference = Image.open(root.parent / "images" /
                           f"{load_json(root.parent / 'image_rows.json')[0]}.jpg")
    calibration = site.prepare(canvas(reference), "left")
    vision, decoder = lens(site, calibration, tokens)
    print(f"Computed native visual and answer-token Jacobians for {len(tokens)} readouts", flush=True)

    def maps(target):
        a, b = pythia[anchor_ids], target[:len(train)]
        return (a.mean(0), fit_map(a - a.mean(0), b - b.mean(0)),
                fit_map(a - a.mean(0), b - b.mean(0), shuff=True))

    to_visual = maps(vision)
    to_decoder = maps(decoder)
    visual_targets, decoder_targets = vision[len(train):], decoder[len(train):]
    # Pythia has a calibrated row for lion but not every test label. Estimate the
    # missing rows directly on the same calibration passages at the same depth.
    novel = np.load(root / "visual_pilot_pythia.npy")
    cases = []
    for group in PAIRS:
        for source in group:
            target = group[1] if group[0] == source else group[0]
            sw, tw = PHOTOS[source], PHOTOS[target]
            si, ti = names.index(sw), names.index(tw)
            donation = novel[ti] - novel[si]
            for row in [c for c in examples(root) if c["word"] == sw][:2]:
                image = canvas(Image.open(row["file"]))
                entry = {"photo_row": row["row"], "original": sw, "target": tw, "sides": {}}
                for side in ("left", "right"):
                    patch_state, left, prefill, score = site.prepare(image, side)
                    baseline_state = prefill(patch_state)
                    vscale = float(mx.median(mx.linalg.norm(patch_state.astype(mx.float32), axis=-1)).item())
                    tscale = float(mx.linalg.norm(baseline_state[0, -1].astype(mx.float32)).item())
                    raw_scores = score(baseline_state)
                    possibilities = (sw, tw)
                    records = {"base": runner.score(raw_scores, sw, possibilities)}
                    for label, direction in (("native_visual", visual_targets[ti] - visual_targets[si]),
                                             ("mapped_visual", donation @ to_visual[1]),
                                             ("shuffled_visual", donation @ to_visual[2]),
                                             ("native_answer", decoder_targets[ti] - decoder_targets[si]),
                                             ("mapped_answer", donation @ to_decoder[1]),
                                             ("shuffled_answer", donation @ to_decoder[2])):
                        records[label] = {}
                        for strength in STRENGTHS:
                            delta = mx.array(vector(mx.array(direction)), dtype=baseline_state.dtype)
                            if label.endswith("visual"):
                                output = score(prefill(patch_state + left * (strength * vscale * delta)))
                            else:
                                modified = mx.concatenate([baseline_state[:, :-1],
                                                           baseline_state[:, -1:] + strength * tscale * delta], axis=1)
                                output = score(modified)
                            records[label][str(strength)] = runner.score(output, tw, possibilities)
                    entry["sides"][side] = records
                cases.append(entry)
    save(Path("outputs/results_jspace_visual_patch_pilot.json"),
         {"calibration_words": [w for _, w in train], "questions": {s: question(s) for s in ("left", "right")},
          "strengths": STRENGTHS, "cases": cases, "peak_mlx_bytes": mx.get_peak_memory()})


def pythia(root):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import jspace_replication as core
    model = AutoModelForCausalLM.from_pretrained(root.parent / "pythia", dtype=torch.float32,
                                                attn_implementation="eager").eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(root.parent / "pythia")
    ids = [tokenizer.encode(" " + w, add_special_tokens=False) for w in PHOTOS.values()]
    assert all(len(v) == 1 for v in ids)
    readout = model.embed_out.weight[[v[0] for v in ids]] * model.gpt_neox.final_layer_norm.weight
    readout = readout - readout.mean(dim=-1, keepdim=True)
    rows = []
    for _, passage in load_json(root.parent / "texts.json")[:core.N_TEXT_CAL]:
        state = {}
        def capture(_m, _args, output):
            state["source"] = output[0].detach().requires_grad_(True)
            return (state["source"], *output[1:])
        def before_norm(_m, args, _kwargs):
            state["final"] = args[0]
        with core.hook(model.gpt_neox.layers[core.LM_MID], capture), core.hook(
            model.gpt_neox.final_layer_norm, before_norm, pre=True
        ):
            model.gpt_neox(torch.tensor([passage]), use_cache=False)
        scores = readout @ state["final"][0].sum(dim=0)
        rows.append(core.grad_rows(scores, state["source"], slice(None)))
    np.save(root / "visual_pilot_pythia.npy", np.mean(rows, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("pythia", "vision"), required=True)
    args = parser.parse_args()
    mx.set_cache_limit(32 * 1024**2)
    mx.set_memory_limit(4 * 1024**3)
    if args.stage == "pythia":
        import torch
        torch.set_num_threads(4)
        pythia(args.checkpoint_dir)
    else:
        run(args.checkpoint_dir)
