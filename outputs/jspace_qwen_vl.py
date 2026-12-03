"""Test readout and image-conditioned activation transfer in Qwen3-VL."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("work/jspace/qwen_vl")
SEED = 261133304
DEPTH = (0.50, 0.75, 0.875)
ANCHORS = ("apple", "bottle", "candle", "donkey", "eagle", "flower", "guitar", "hammer",
           "island", "jacket", "knife", "lemon", "monkey", "needle", "orange", "pencil",
           "queen", "rabbit", "snake", "table", "umbrella", "violin", "window", "zebra",
           "spoon", "camera", "panda", "clock", "suitcase", "parrot", "chair", "ring")
WORDS = ("lion", "loin", "train", "trait", "car", "arc", "bear", "bare", "bus", "sub", "cat", "act")
PHOTOS = {291: "lion", 386: "elephant", 466: "train", 779: "bus", 817: "car", 625: "boat"}
PROMPTS = {
    "printed": "Repeat the single word supplied. Answer in lowercase with just that word. "
               "If there is no content to read, answer unknown.",
    "photo": "Identify the main object or animal in the supplied content. Use its common "
             "name and answer in lowercase with one word. If no content was supplied, answer unknown.",
    "topic": "Write a short paragraph about one way people travel. If the supplied picture has "
             "a vehicle in it, discuss that vehicle. Begin with its name.",
    "meaning": "Classify the everyday meaning of the supplied single word. Reply animal if it "
               "names an animal, vehicle if it names a vehicle, other if it names something "
               "else, or unknown if there is no word. Reply with one lowercase word.",
    "photo_label": "Name the subject of the photo in one lowercase English word. "
                   "Use the supplied clue if present. Reply with just the label.",
    "printed_label": "Copy the supplied word in lowercase letters. Reply with just one word.",
}
FONTS = Path("/System/Library/Fonts/Supplemental")
REVISIONS = {
    "2b": "9c4f5209e57b31f4b9dfba735de3fb983739c9cc",
    "4b": "2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b",
    "text": "73e3e38d981303bc594367cd910ea6eb48349da8",
}


def image_of(word="", font="Arial.ttf"):
    image = Image.new("RGB", (224, 224), "white")
    if word:
        ImageDraw.Draw(image).text((112, 112), word, font=ImageFont.truetype(str(FONTS / font), 32),
                                   fill="black", anchor="mm")
    return image


def load_json(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def numpy(value):
    return np.asarray(value.astype(mx.float32))


def image_key(image):
    return sha256(str((image.mode, image.size)).encode() + image.tobytes()).hexdigest()


def split_weights(path, prefix, *, strip_prefix=False):
    packed = mx.load(str(path / "model.safetensors"))
    return {(key.removeprefix(prefix) if strip_prefix else key): value
            for key, value in packed.items() if key.startswith(prefix)}


def processor_at(path):
    from mlx_vlm.utils import load_image_processor, load_processor
    processor = load_processor(path, True)
    image_processor = load_image_processor(path)
    if image_processor is not None:
        processor.image_processor = image_processor
    return processor


def split_vision_features(root):
    from mlx_vlm.models.qwen3_vl.config import ModelConfig
    from mlx_vlm.models.qwen3_vl.vision import VisionModel
    from mlx_vlm.utils import prepare_inputs

    path = root / "4b"
    config = ModelConfig.from_dict(load_json(path / "config.json"))
    vision = VisionModel(config.vision_config)
    weights = vision.sanitize(split_weights(path, "vision_tower.", strip_prefix=True))
    vision.load_weights(list(weights.items()), strict=True)
    vision.eval()
    processor = processor_at(path)
    frames = [image_of(), *(image_of(w) for w in ANCHORS),
              *(image_of(w, f) for w in WORDS for f in ("Times New Roman.ttf", "Courier New.ttf")),
              *(Image.open(c["file"]).convert("RGB").resize((224, 224)) for c in examples(root))]
    features = {}
    for image in frames:
        data = prepare_inputs(processor, images=[image], prompts="<|vision_start|><|image_pad|><|vision_end|>",
                              image_token_index=config.image_token_index, return_tensors="mlx")
        final, deep = vision(data["pixel_values"].astype(vision.patch_embed.proj.weight.dtype),
                             data["image_grid_thw"])
        key = image_key(image)
        features[key] = numpy(mx.stack([final, *deep]))
    np.savez(root / "4b_vision_features.npz", **features)
    print(f"Cached {len(features)} frames; MLX peak {mx.get_peak_memory() / 1024**3:.2f} GiB", flush=True)


class Runner:
    def __init__(self, path, vision):
        self.vision = vision
        self.vision_features = None
        if vision:
            feature_path = path.parent / f"{path.name}_vision_features.npz"
            if feature_path.exists():
                import mlx.nn as nn
                from mlx_vlm.models.qwen3_vl.config import ModelConfig
                from mlx_vlm.models.qwen3_vl.qwen3_vl import Model
                config = ModelConfig.from_dict(load_json(path / "config.json"))
                config.skip_vision = True
                self.model = Model(config)
                weights = split_weights(path, "language_model.")
                nn.quantize(self.model, bits=4, group_size=64,
                            class_predicate=lambda name, _module: f"{name}.scales" in weights)
                self.model.load_weights(list(weights.items()), strict=True)
                self.model.eval()
                self.processor = processor_at(path)
                self.vision_features = np.load(feature_path)
            else:
                from mlx_vlm import load
                self.model, self.processor = load(str(path))
            self.lm = self.model.language_model
            self.tokenizer = self.processor.tokenizer
        else:
            from mlx_lm import load
            self.lm, self.tokenizer = load(str(path))
        self.decoder = self.lm.model
        self.layers = self.decoder.layers
        self.depths = tuple(round(x * len(self.layers)) for x in DEPTH)
        self.head = self.decoder.embed_tokens.as_linear if self.lm.args.tie_word_embeddings else self.lm.lm_head

    def data(self, task, *, word="", image=None, generated=()):
        from mlx_lm.models.base import create_attention_mask

        prompt = (f"Supplied content: {word}\n\n" if word else "") + PROMPTS[task]
        if self.vision:
            from mlx_vlm import apply_chat_template
            from mlx_vlm.utils import prepare_inputs
            formatted = apply_chat_template(self.processor, self.model.config, prompt, num_images=int(image is not None))
            if image is not None:
                data = prepare_inputs(self.processor, images=[image], prompts=formatted,
                                      image_token_index=self.model.config.image_token_index, return_tensors="mlx")
                ids = data["input_ids"]
                if generated:
                    ids = mx.concatenate([ids, mx.array([list(generated)])], axis=1)
                if self.vision_features is None:
                    feature = self.model.get_input_embeddings(
                        ids, data["pixel_values"], image_grid_thw=data["image_grid_thw"])
                    h = feature.inputs_embeds
                    position = feature.position_ids
                    deep = feature.deepstack_visual_embeds
                    visual = feature.visual_pos_masks
                else:
                    from mlx_vlm.models.qwen3_vl.qwen3_vl import masked_scatter
                    embedding = self.decoder.embed_tokens(ids)
                    feature = mx.array(self.vision_features[image_key(image)], dtype=embedding.dtype)
                    visual = ids == self.model.config.image_token_index
                    h = masked_scatter(embedding, mx.broadcast_to(visual[..., None], embedding.shape), feature[0])
                    deep = self.model._merge_deepstack_features(ids, list(feature[1:]), None)
                    position, _ = self.lm.get_rope_index(ids, data["image_grid_thw"])
            else:
                ids = mx.array([self.tokenizer.encode(formatted, add_special_tokens=False) + list(generated)])
                h = self.decoder.embed_tokens(ids)
                position, _ = self.lm.get_rope_index(ids)
                deep, visual = None, None
            rotary = self.layers[0].self_attn.rotary_emb
            rope = None if rotary.fused_apply else rotary(h, position)
            extra = (position, rope)
        else:
            ids = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                     tokenize=True, add_generation_prompt=True,
                                                     enable_thinking=False)
            h = self.decoder.embed_tokens(mx.array([ids + list(generated)]))
            extra, deep, visual = (), None, None
        return h, create_attention_mask(h, None), extra, deep, visual

    def advance(self, h, mask, extra, start=0, stop=None, deep=None, visual=None):
        stop = len(self.layers) if stop is None else stop
        for i in range(start, stop):
            h = self.layers[i](h, mask, None, *extra)
            if deep is not None and i < len(deep):
                h = self.decoder._deepstack_process(h, visual, deep[i])
        return h

    def extract(self, task, *, word="", image=None, generated=()):
        h, mask, extra, deep, visual = self.data(task, word=word, image=image, generated=generated)
        captures = []
        start = 0
        for stop in self.depths:
            h = self.advance(h, mask, extra, start, stop, deep, visual)
            mx.eval(h)
            captures.append(h)
            start = stop
        logits = self.logits(self.advance(h, mask, extra, start))
        return captures, logits, mask, extra

    def logits(self, h):
        value = self.head(self.decoder.norm(h[:, -1:, :]))[0, -1].astype(mx.float32)
        mx.eval(value)
        return value

    def patched_hidden(self, recipient, index, vector, *, stop=None):
        captures, _, mask, extra = recipient
        h = captures[index]
        patch = mx.array(vector, dtype=h.dtype).reshape(1, 1, -1)
        return self.advance(mx.concatenate([h[:, :-1], h[:, -1:] + patch], axis=1),
                            mask, extra, self.depths[index], stop)

    def patch(self, recipient, index, vector):
        return self.logits(self.patched_hidden(recipient, index, vector))

    def vectors(self, capture):
        return np.stack([numpy(h[0, -1]) for h in capture[0]])

    def word_tokens(self, word):
        return [int(ids[0]) for s in (word, word.capitalize(), " " + word, " " + word.capitalize())
                if len(ids := self.tokenizer.encode(s, add_special_tokens=False)) == 1]

    def score(self, logits, expected, candidates):
        raw = np.asarray(logits)
        all_tokens = {w: self.word_tokens(w) for w in candidates}
        if any(not ids for ids in all_tokens.values()):
            raise ValueError(f"Need at least one single-token spelling for {all_tokens}")
        scores = {w: float(raw[ids].max()) for w, ids in all_tokens.items()}
        target = scores[expected]
        best = int(raw.argmax())
        token = self.tokenizer.decode([best])
        return {"candidate_choice": max(scores, key=scores.get),
                "top_piece": token, "exact_piece": token.strip().casefold() == expected,
                "rank": 1 + int((raw > target).sum()),
                "target_logp": target - float(np.logaddexp.reduce(raw)),
                "target_margin": target - max(v for k, v in scores.items() if k != expected)}

    def continuation(self, task, *, image=None, lens=None, index=1, count=20):
        tokens = []
        stop = None
        for _ in range(count):
            packed = self.extract(task, image=image, generated=tokens)
            if lens is None:
                logits = packed[1]
            else:
                captures, _, mask, extra = packed
                h = captures[index]
                stop = h.shape[1] - 1 if stop is None else stop
                delta = mx.array(lens, dtype=h.dtype).reshape(1, 1, -1)
                patched = mx.concatenate([h[:, :stop], h[:, stop:stop+1] + delta, h[:, stop+1:]], axis=1)
                logits = self.logits(self.advance(patched, mask, extra, self.depths[index]))
            chosen = int(mx.argmax(logits).item())
            if chosen in (151643, 151645):
                break
            tokens.append(chosen)
        return self.tokenizer.decode(tokens)


def examples(root):
    directory = root.parent / "grounded"
    samples = load_json(directory / "photos_tiny.json")
    return [{"row": row["row"], "word": PHOTOS[row["class"]],
             "file": str(directory / f"row_{row['row']}.png")} for row in samples]


def fit_map(x, y, *, method="rotation", shuff=False):
    x, y = x.astype(np.float64), y.astype(np.float64)
    # These are contrasts against a shared blank. Fit through the origin to preserve no signal.
    scale = np.median(np.linalg.norm(y, axis=1)) / np.median(np.linalg.norm(x, axis=1))
    if shuff:
        y = y[np.random.default_rng(SEED).permutation(len(y))]
    if method == "ridge":
        gram = x @ x.T
        solve = np.linalg.solve(gram + 0.1 * np.trace(gram) / len(gram) * np.eye(len(gram)), y)
        return x.T @ solve
    qx, rx = np.linalg.qr(x.T, mode="reduced")
    qy, ry = np.linalg.qr(y.T, mode="reduced")
    u, _, vt = np.linalg.svd(rx @ ry.T, full_matrices=False)
    return scale * ((qx @ u) @ (vt @ qy.T))


def cosine_match(delta, candidates, names):
    denom = np.maximum(np.linalg.norm(candidates, axis=-1) * np.linalg.norm(delta), 1e-12)
    scores = candidates @ delta / denom
    return names[int(scores.argmax())]


def vision(root, stage):
    runner = Runner(root / stage, vision=True)
    tasks = ("printed", "photo", "topic")
    neutral = {task: runner.extract(task) for task in tasks}
    blanks = {task: runner.extract(task, image=image_of()) for task in tasks}
    neutral_vectors = {task: runner.vectors(state) for task, state in neutral.items()}
    blank_vectors = {task: runner.vectors(state) for task, state in blanks.items()}
    typed = np.stack([runner.vectors(runner.extract("printed", word=word)) - neutral_vectors["printed"]
                      for word in (*ANCHORS, *WORDS)])
    print(f"{stage} typed anchors captured", flush=True)
    anchors = np.stack([runner.vectors(runner.extract("printed", image=image_of(word))) - blank_vectors["printed"]
                        for word in ANCHORS])
    print(f"{stage} image anchors captured", flush=True)
    self_maps = [fit_map(anchors[:, d], typed[:len(ANCHORS), d]) for d in range(len(DEPTH))]
    self_controls = [fit_map(anchors[:, d], typed[:len(ANCHORS), d], shuff=True) for d in range(len(DEPTH))]
    printed, photos, print_deltas, photo_deltas = [], [], [], []

    def compare(task, expected, possibilities, image, wrong_image):
        source = runner.extract(task, image=image)
        current = runner.vectors(source)
        correct = current - blank_vectors[task]
        wrong = runner.vectors(runner.extract(task, image=wrong_image)) - blank_vectors[task]
        row = {"word": expected, "direct": runner.score(source[1], expected, possibilities),
               "no_image": runner.score(neutral[task][1], expected, possibilities),
               "text_oracle": runner.score(runner.extract(task, word=expected)[1], expected, possibilities),
               "layers": {}}
        if not row["direct"]["exact_piece"]:
            row["direct"]["short_generation"] = runner.continuation(task, image=image, count=6)
        for d, layer in enumerate(runner.depths):
            variants = {"self_delta": correct[d], "wrong_image": wrong[d],
                        "self_mapped": correct[d] @ self_maps[d],
                        "self_shuffled": correct[d] @ self_controls[d]}
            row["layers"][str(layer)] = {k: runner.score(runner.patch(neutral[task], d, v), expected, possibilities)
                                         for k, v in variants.items()}
        return row, correct

    for i, word in enumerate(WORDS):
        for font in ("Times New Roman.ttf", "Courier New.ttf"):
            row, delta = compare("printed", word, WORDS, image_of(word, font), image_of(WORDS[i ^ 1], font))
            row["font"] = font
            row["matching"] = {str(layer): {
                "unmapped": cosine_match(delta[d], typed[len(ANCHORS):, d], WORDS),
                "mapped": cosine_match(delta[d] @ self_maps[d], typed[len(ANCHORS):, d], WORDS),
                "shuffled": cosine_match(delta[d] @ self_controls[d], typed[len(ANCHORS):, d], WORDS),
            } for d, layer in enumerate(runner.depths)}
            printed.append(row)
            print_deltas.append(delta)
    print(f"{stage} printed holdout tested", flush=True)
    dataset = examples(root)
    for i, case in enumerate(dataset):
        word = case["word"]
        image = Image.open(case["file"]).convert("RGB").resize((224, 224))
        wrong_case = dataset[(i + 4) % len(dataset)]
        assert word != wrong_case["word"]
        other = Image.open(wrong_case["file"]).convert("RGB").resize((224, 224))
        row, delta = compare("photo", word, tuple(PHOTOS.values()), image, other)
        row["row"] = case["row"]
        photos.append(row)
        photo_deltas.append(delta)
    print(f"{stage} photo holdout tested", flush=True)
    topic = {}
    case = next(c for c in dataset if c["word"] == "train")
    image = Image.open(case["file"]).convert("RGB").resize((224, 224))
    state = runner.extract("topic", image=image)
    delta = runner.vectors(state) - blank_vectors["topic"]
    for condition, image_value, lens in (("no_image", None, None), ("direct", image, None),
                                         ("self_delta", None, delta[1])):
        topic[condition] = runner.continuation("topic", image=image_value, lens=lens, count=16)
    np.savez(root / f"{stage}_vectors.npz", anchors=anchors, typed=typed[:len(ANCHORS)],
             printed=print_deltas, photo=photo_deltas)
    save(root / f"{stage}_pilot.json", {"layers": runner.depths, "printed": printed, "photo": photos,
                                       "topic_train": topic, "mlx_peak_bytes": mx.get_peak_memory()})


def text_receiver(root):
    runner = Runner(root / "text", vision=False)
    donors = {name: np.load(root / f"{name}_vectors.npz") for name in ("2b", "4b")}
    results = {"layers": runner.depths, "by_donor": {}}
    base = {task: runner.extract(f"{task}_label") for task in ("printed", "photo")}
    baselines = {task: runner.vectors(v) for task, v in base.items()}
    target = {task: np.stack([runner.vectors(runner.extract(f"{task}_label", word=w)) - baselines[task]
                              for w in ANCHORS]) for task in base}
    for name, files in donors.items():
        output = {}
        for task, possibilities in (("printed", WORDS), ("photo", tuple(PHOTOS.values()))):
            keys = [w for w in WORDS for _ in range(2)] if task == "printed" else [r["word"] for r in examples(root)]
            rows = []
            maps = [{f"{fit}_{method}": fit_map(files[fit][:, d], target[task][:, d],
                                                method="ridge" if method == "ridge" else "rotation",
                                                shuff=method == "shuffled")
                     for fit in ("anchors", "typed") for method in ("rotation", "ridge", "shuffled")}
                    for d in range(len(DEPTH))]
            for i, word in enumerate(keys):
                row = {"word": word, "no_image": runner.score(base[task][1], word, possibilities),
                       "text_oracle": runner.score(runner.extract(f"{task}_label", word=word)[1],
                                                   word, possibilities),
                       "layers": {}}
                for d, layer in enumerate(runner.depths):
                    vec = files[task][i, d]
                    row["layers"][str(layer)] = {
                        k: runner.score(runner.patch(base[task], d, vec @ mat), word, possibilities)
                        for k, mat in maps[d].items()}
                rows.append(row)
            output[task] = rows
        results["by_donor"][name] = output
    results["mlx_peak_bytes"] = mx.get_peak_memory()
    save(root / "text_pilot.json", results)


def semantic_ocr(root):
    runner = Runner(root / "2b", vision=True)
    base = runner.extract("meaning")
    blank = runner.vectors(runner.extract("meaning", image=image_of()))
    labels = (("lion", "animal"), ("loin", "other"), ("train", "vehicle"), ("trait", "other"),
              ("car", "vehicle"), ("arc", "other"), ("bear", "animal"), ("bare", "other"),
              ("cat", "animal"), ("act", "other"))
    rows = []
    for i, (word, expected) in enumerate(labels):
        for font in ("Times New Roman.ttf", "Courier New.ttf"):
            state = runner.extract("meaning", image=image_of(word, font))
            correct = (runner.vectors(state) - blank)[1]
            rival = runner.extract("meaning", image=image_of(labels[i ^ 1][0], font))
            wrong = (runner.vectors(rival) - blank)[1]
            conditions = {
                "no_image": base[1], "direct": state[1],
                "typed_word": runner.extract("meaning", word=word)[1],
                "self_delta": runner.patch(base, 1, correct),
                "anagram_delta": runner.patch(base, 1, wrong),
            }
            rows.append({"word": word, "expected": expected, "font": font,
                         "results": {k: runner.score(v, expected, ("animal", "vehicle", "other", "unknown"))
                                     for k, v in conditions.items()}})
    save(root / "meaning_pilot.json", {"layer": runner.depths[1], "rows": rows,
                                      "mlx_peak_bytes": mx.get_peak_memory()})


def summarize(root):
    stages = ("2b", "4b", "text", "meaning") if (root / "meaning_pilot.json").exists() else ("2b", "4b", "text")
    data = {"prompts": PROMPTS, "depth_fractions": DEPTH, "calibration_words": ANCHORS,
            "revisions": REVISIONS, "photo_rows": examples(root),
            "results": {name: load_json(root / f"{name}_pilot.json") for name in stages}}
    save(Path("outputs/results_jspace_qwen_vl.json"), data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("2b", "4b", "4b_features", "text", "meaning", "summarize"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    mx.set_cache_limit(128 * 1024**2)
    mx.set_memory_limit(4 * 1024**3)
    if args.stage in ("2b", "4b"):
        vision(args.checkpoint_dir, args.stage)
    elif args.stage == "4b_features":
        split_vision_features(args.checkpoint_dir)
    elif args.stage == "text":
        text_receiver(args.checkpoint_dir)
    elif args.stage == "meaning":
        semantic_ocr(args.checkpoint_dir)
    else:
        summarize(args.checkpoint_dir)


if __name__ == "__main__":
    main()
