"""Grounded vision/text steering and a printed-word probe."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch

import jspace_replication as core


CLASSES = {
    291: "lion", 386: "elephant", 466: "train",
    779: "bus", 817: "car", 625: "boat",
}
ANAGRAMS = ("loin", "elehpant", "trian", "usb", "acr", "baot")
PAIRS = ((291, 386), (466, 779), (817, 625))
CUES = {
    291: "It is a big cat with a mane that roars and lives in a pride. This animal is a",
    386: "It is a large land animal with a long trunk and tusks. This animal is an",
    466: "It travels on rails and pulls several connected passenger cars. This vehicle is a",
    779: "It takes children to school and has a driver and many seats. This vehicle is a",
    817: "It is a road vehicle that a family can drive and park in a garage. It is a",
    625: "It floats on water and can carry its passengers across a lake. It is a",
}
QUESTION = ("Answer the question with the common name of the animal or the type of vehicle. "
            "Use a single word.\n\nQuestion: What is shown in the picture?\nAnswer:")
OPEN = ("Write one short paragraph about a common mode of transportation. "
        "Pick one mode and explain what people use it for.\n\nOne common mode of transportation is the")
CLOZE = ("Look at the photograph, identify what it shows, and complete the following sentence "
         "with one word. The main subject of the photograph is the")
ALIASES = {547: "train", 820: "train", 385: "elephant", 436: "car",
           511: "car", 609: "car", 656: "car", 751: "car",
           654: "bus", 874: "bus", 472: "boat", 554: "boat", 576: "boat",
           628: "boat", 780: "boat", 814: "boat"}


def read_json(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def load_images(root):
    import pyarrow.parquet as pq
    from PIL import Image

    labels = read_json(root / "tiny_rows.json")["features"][1]["type"]["names"]
    imagenet = read_json(root / "imagenet_class_index.json")
    wanted = {labels.index(imagenet[str(c)][0]): c for c in CLASSES}
    counts = dict.fromkeys(CLASSES, 0)
    samples = []
    index = 0
    for batch in pq.ParquetFile(root / "grounded/tiny_valid.parquet").iter_batches(batch_size=256):
        for row in batch.to_pylist():
            class_id = wanted.get(row["label"])
            if class_id is not None and counts[class_id] < 4:
                image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                samples.append((index, class_id, image))
                counts[class_id] += 1
            index += 1
        if min(counts.values()) == 4:
            break
    assert len(samples) == 24
    return sorted(samples, key=lambda row: (list(CLASSES).index(row[1]), row[0]))


def pixels(root, image):
    from PIL import Image, ImageOps

    config = read_json(root / "deit/preprocessor_config.json")
    image = ImageOps.fit(image, (224, 224), method=Image.Resampling.BICUBIC)
    array = np.array(image, dtype=np.float32) / 255
    array = (array - np.asarray(config["image_mean"], dtype=np.float32)) / np.asarray(
        config["image_std"], dtype=np.float32)
    return torch.from_numpy(array).permute(2, 0, 1)


def calibration(root):
    concepts = read_json(root / "concepts.json")
    # Hold the target classes out in both directions, including the bullet-train row.
    fit = [i for i, row in enumerate(concepts[:core.N_TRAIN]) if row["id"] not in CLASSES
           and row["id"] not in ALIASES and row["word"] not in CLASSES.values()]
    return concepts, fit


def mappings(source, target):
    source = source.astype(np.float64)
    target = target.astype(np.float64)
    a, b = source - source.mean(0), target - target.mean(0)
    order = np.random.default_rng(core.SEED).permutation(len(b))
    return source.mean(0), core.rotation(a, b), core.rotation(a, b[order])


def project(vector, map_data, *, shuffled=False, center=True):
    mean, real, control = map_data
    direction = ((vector - mean) if center else vector) @ (control if shuffled else real)
    return torch.tensor(core.unit_rows(direction[None])[0], dtype=torch.float32)


def vision_inputs(root, *, size):
    from transformers import ViTForImageClassification

    directory = root / "grounded"
    model_path = root / ("deit" if size == "tiny" else "within/deit-small")
    model = ViTForImageClassification.from_pretrained(
        model_path, attn_implementation="eager").eval().requires_grad_(False)
    records, gradients, contrast_gradients = [], [], []
    for index, expected, image in load_images(root):
        saved = {}

        def capture(_module, _args, state):
            saved["hidden"] = state.detach().requires_grad_(True)
            return saved["hidden"]

        with core.hook(model.vit.encoder.layer[core.VIT_LATE], capture):
            logits = model(pixels(root, image)[None]).logits[0]
        pred = int(logits.argmax())
        label = CLASSES.get(pred, ALIASES.get(pred))
        alternatives = [c for c in CLASSES if CLASSES[c] != label]
        rival = max(alternatives, key=lambda c: float(logits[c].detach()))
        gradient = torch.autograd.grad(logits[pred], saved["hidden"], retain_graph=True)[0][0, 1:].mean(0)
        contrast = torch.autograd.grad(logits[pred] - logits[rival], saved["hidden"])[0][0, 1:].mean(0)
        records.append({"row": index, "class": expected, "predicted_id": pred,
                        "predicted_label": model.config.id2label[pred],
                        "normalized_label": label, "contrast_rival": rival})
        gradients.append(gradient.numpy())
        contrast_gradients.append(contrast.numpy())
        if size == "tiny":
            image.save(directory / f"row_{index}.png")
    save(directory / f"photos_{size}.json", records)
    np.save(directory / f"photos_{size}.npy", np.asarray(gradients))
    np.save(directory / f"photos_{size}_contrast.npy", np.asarray(contrast_gradients))


def text_run(root):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = root / "grounded"
    tokenizer = AutoTokenizer.from_pretrained(root / "pythia")
    model = AutoModelForCausalLM.from_pretrained(
        root / "pythia", dtype=torch.float32, attn_implementation="eager"
    ).eval().requires_grad_(False)
    concepts, fit = calibration(root)
    lm_mid = np.load(root / "lm_mid.npy").mean(0)
    lm_late = np.load(root / "lm_late.npy").mean(0)
    scales = read_json(root / "within/lm_evaluation.json")["scale"]
    ids = {c: tokenizer.encode(" " + label, add_special_tokens=False)
           for c, label in CLASSES.items()}
    assert all(len(v) == 1 for v in ids.values())
    tokens = {c: v[0] for c, v in ids.items()}
    layer = model.gpt_neox.layers[core.LM_MID]

    def encode(prompt):
        return tokenizer.encode(prompt, add_special_tokens=False)

    @torch.no_grad()
    def run(sequence, direction=None, stop=None):
        def inject(_m, _a, output):
            h = output[0].clone()
            h[:, 16:stop] += scales * direction
            return (h, *output[1:])

        values = torch.tensor([sequence])
        if direction is None:
            return model(values, use_cache=False).logits[0, -1]
        with core.hook(layer, inject):
            return model(values, use_cache=False).logits[0, -1]

    def top(logits):
        return tokenizer.decode([int(logits.argmax())])

    def score(logits, expected, candidates):
        chosen = max(candidates, key=lambda c: float(logits[tokens[c]]))
        target = logits[tokens[expected]]
        others = [tokens[c] for c in candidates if c != expected]
        rank = 1 + int((logits > target).sum())
        return {"choice": CLASSES[chosen], "top_token": top(logits), "rank": rank,
                "candidate_margin": float(target - logits[others].mean())}

    def generate(prompt, direction=None):
        sequence = encode(prompt)
        stop = len(sequence)
        for _ in range(16):
            sequence.append(int(run(sequence, direction, stop).argmax()))
        return tokenizer.decode(sequence[stop:])

    report = {"fit_count": len(fit), "question_prompt": QUESTION, "open_prompt": OPEN,
              "donors": {}, "cues": CUES}
    question_tokens = encode(QUESTION)
    transport = [c for c in CLASSES if c not in PAIRS[0]]
    open_tokens = encode(OPEN)
    base = run(question_tokens)
    open_base = run(open_tokens)
    for size, file in (("tiny", root / "vit.npy"), ("small", directory / "vit_small.npy")):
        records = read_json(directory / f"photos_{size}.json")
        vision = np.load(file).mean(0)
        map_data = mappings(vision[fit], lm_mid[fit])
        directions = np.load(directory / f"photos_{size}.npy")
        for i, (row, v) in enumerate(zip(records, directions)):
            class_id = row["class"]
            label = row["normalized_label"] or row["predicted_label"].split(",")[0]
            classified = f"The image classifier says the picture shows: {label}.\n\n"
            swapped_idx = next(j for j, record in enumerate(records)
                               if record["class"] != class_id)
            good = project(v, map_data)
            controls = {"baseline": base,
                        "rotation": run(question_tokens, good, len(question_tokens)),
                        "shuffled": run(question_tokens, project(v, map_data, shuffled=True),
                                        len(question_tokens)),
                        "other_image": run(question_tokens, project(directions[swapped_idx], map_data),
                                           len(question_tokens)),
                        "text_label": run(encode(classified + QUESTION))}
            row["question"] = {key: score(logits, class_id, CLASSES) for key, logits in controls.items()}
            if class_id in transport:
                logits = run(open_tokens, good, len(open_tokens))
                row["open"] = {k: score(out, class_id, transport) for k, out in
                               (("baseline", open_base), ("rotation", logits),
                                ("shuffled", run(open_tokens, project(v, map_data, shuffled=True), len(open_tokens))),
                                ("text_label", run(encode(classified + OPEN))))}
            if i % 4 == 0:
                row["question_generated"] = {
                    "baseline": generate(QUESTION), "rotation": generate(QUESTION, good),
                    "text_label": generate(classified + QUESTION)}
                if class_id in (466, 817):
                    row["open_generated"] = {
                        "baseline": generate(OPEN), "rotation": generate(OPEN, good),
                        "text_label": generate(classified + OPEN)}
        report["donors"][size] = records

    # Extract one context-conditioned Jacobian after Pythia chooses a word.
    cue_vectors, cue_rows = [], []
    readout = model.embed_out.weight * model.gpt_neox.final_layer_norm.weight
    for pair in PAIRS:
        for expected in pair:
            saved = {}

            def capture(_m, _a, output):
                saved["state"] = output[0].detach().requires_grad_(True)
                return (saved["state"], *output[1:])

            def before_norm(_m, args, _kwargs):
                saved["last"] = args[0][0, -1]

            with core.hook(model.gpt_neox.layers[core.LM_LATE], capture), core.hook(
                model.gpt_neox.final_layer_norm, before_norm, pre=True
            ):
                logits = model(torch.tensor([encode(CUES[expected])]), use_cache=False).logits[0, -1]
            logits = logits.detach()
            chosen = max(pair, key=lambda c: float(logits[tokens[c]]))
            row = readout[tokens[chosen]]
            grad = torch.autograd.grad((row - row.mean()) @ saved["last"], saved["state"])[0]
            cue_vectors.append(grad[0, -1].numpy())
            cue_rows.append({"expected": expected, "chosen": chosen, "top_token": top(logits),
                             "pair": pair, "margin": float(logits[tokens[expected]] -
                                                          logits[tokens[next(c for c in pair if c != expected)]])})

    # Average word-defined J-lenses for the rendered-word and reverse controls.
    word_samples = []
    word_readout = readout[list(tokens.values())]
    word_readout = word_readout - word_readout.mean(dim=-1, keepdim=True)
    for _, passage in read_json(root / "texts.json")[:core.N_TEXT_CAL]:
        with core.hook(model.gpt_neox.layers[core.LM_LATE], capture), core.hook(
            model.gpt_neox.final_layer_norm, before_norm, pre=True
        ):
            model(torch.tensor([passage]), use_cache=False)
        word_samples.append(core.grad_rows(word_readout @ saved["last"], saved["state"], slice(-1, None)))
    np.save(directory / "cues.npy", np.asarray(cue_vectors))
    np.save(directory / "words.npy", np.mean(word_samples, axis=0))
    save(directory / "cues.json", cue_rows)

    # Matched size comparison using exactly the original held-out words and anchors.
    held = np.arange(core.N_TRAIN, len(concepts))
    tokens_all = [row["token"] for row in concepts]
    report["matched_size_steering"] = {}
    for size, file in (("tiny", root / "vit.npy"), ("small", directory / "vit_small.npy")):
        v = np.load(file).mean(0)
        map_data = mappings(v[fit], lm_mid[fit])
        values = {"rotation": [], "shuffled": []}
        for _, passage in read_json(root / "texts.json")[core.N_TEXT_CAL:]:
            baseline = run(passage)[tokens_all]
            for kind, rows in values.items():
                lifts = []
                for i in held:
                    direction = project(v[i], map_data, shuffled=kind == "shuffled")
                    delta = run(passage, direction, len(passage))[tokens_all] - baseline
                    lifts.append(float(delta[i] - (delta.sum() - delta[i]) / (len(delta)-1)))
                rows.append(lifts)
        report["matched_size_steering"][size] = values
    save(directory / "forward.json", report)


def reverse_and_words(root):
    from PIL import Image, ImageDraw, ImageFont
    from transformers import ViTForImageClassification

    directory = root / "grounded"
    worker = ViTForImageClassification.from_pretrained(
        root / "deit", attn_implementation="eager").eval().requires_grad_(False)
    layer = worker.vit.encoder.layer[core.VIT_LATE]
    _, fit = calibration(root)
    lm_late = np.load(root / "lm_late.npy").mean(0)
    vision = np.load(root / "vit.npy").mean(0)
    map_data = mappings(lm_late[fit], vision[fit])
    vectors = np.load(directory / "cues.npy")
    words = np.load(directory / "words.npy")
    cues = read_json(directory / "cues.json")
    scale = read_json(root / "within/vit_evaluation.json")["scale"]
    photos = load_images(root)

    @torch.no_grad()
    def classify(x, direction=None):
        def inject(_m, _a, h):
            result = h.clone()
            result[:, 1:] += scale * direction
            return result

        if direction is None:
            return worker(x[None]).logits[0]
        with core.hook(layer, inject):
            return worker(x[None]).logits[0]

    reverse = []
    word_index = {c: i for i, c in enumerate(CLASSES)}
    for i, cue in enumerate(cues):
        a, b = cue["pair"]
        options = [CLASSES[a], CLASSES[b]]
        desired = cue["expected"]
        p = project(vectors[i], map_data)
        s = project(vectors[i], map_data, shuffled=True)
        wrong = project(vectors[i ^ 1], map_data)
        selected = cue["chosen"]
        other_label = b if selected == a else a
        word_vector = words[word_index[selected]]
        word_difference = word_vector - words[word_index[other_label]]
        calibrated = project(word_vector, map_data)
        contrast = project(word_difference, map_data, center=False)
        shuffled_contrast = project(word_difference, map_data, shuffled=True, center=False)
        for (_, _, left), (_, _, right) in zip([r for r in photos if r[1] == a],
                                               [r for r in photos if r[1] == b]):
            # Both source photos are present in fixed locations for both textual cues.
            canvas = Image.new("RGB", (224, 224), (128, 128, 128))
            canvas.paste(left.resize((112, 112)), (0, 56))
            canvas.paste(right.resize((112, 112)), (112, 56))
            # Preserve each full source image with a 50:50 pixel blend as a second test.
            for layout, image in (("split", pixels(root, canvas)),
                                  ("blend", (pixels(root, left) + pixels(root, right)) / 2)):
                entry = {"options": options, "goal": CLASSES[desired], "cue": CUES[desired],
                         "chosen_by_donor": CLASSES[cue["chosen"]], "layout": layout}
                for key, direction in (("baseline", None), ("rotation", p),
                                       ("shuffled", s), ("opposite_cue", wrong),
                                       ("calibrated_word", calibrated), ("word_contrast", contrast),
                                       ("shuffled_word_contrast", shuffled_contrast)):
                    logits = classify(image, direction)
                    other = b if desired == a else a
                    entry[key] = {"choice": CLASSES[max((a, b), key=lambda c: float(logits[c]))],
                                  "global_top": worker.config.id2label[int(logits.argmax())],
                                  "margin": float(logits[desired] - logits[other])}
                reverse.append(entry)

    # Decoding candidate words from rendered text without selecting a visual class.
    # Compare each word against a letter permutation and a background-only reference.
    fonts = Path("/System/Library/Fonts/Supplemental")
    variants = ("Arial.ttf", "Arial Bold.ttf", "Times New Roman.ttf", "Courier New.ttf")
    real = torch.stack([project(w, map_data) for w in words])
    shuffled = torch.stack([project(w, map_data, shuffled=True) for w in words])
    probes = []

    @torch.no_grad()
    def hidden(image):
        states = []
        with core.hook(layer, lambda _m, _a, value: states.append(value[0, 1:].mean(0))):
            worker(pixels(root, image)[None])
        return states[0]

    def render(string, font_path):
        image = Image.new("RGB", (224, 224), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(str(font_path), 34)
        draw.text((112, 112), string, fill="black", font=font, anchor="mm")
        return image

    blank = hidden(Image.new("RGB", (224, 224), "white"))
    photo_control = []
    for row_id, class_id, image in photos:
        delta = torch.nn.functional.normalize(hidden(image) - blank, dim=0)
        names = list(CLASSES.values())
        photo_control.append({"row": row_id, "word": CLASSES[class_id],
                              "prediction": names[int((real @ delta).argmax())],
                              "shuffled_prediction": names[int((shuffled @ delta).argmax())]})
    printed_states = {}
    for i, (word, scramble) in enumerate(zip(CLASSES.values(), ANAGRAMS)):
        for font in variants:
            delta = hidden(render(word, fonts / font)) - blank
            wrong_delta = hidden(render(scramble, fonts / font)) - blank
            printed_states[word, font] = delta
            unit = torch.nn.functional.normalize(delta, dim=0)
            real_scores = real @ unit
            control_scores = shuffled @ unit
            permutation = torch.nn.functional.normalize(wrong_delta, dim=0)
            probes.append({"word": word, "anagram": scramble, "font": font,
                           "prediction": list(CLASSES.values())[int(real_scores.argmax())],
                           "shuffled_prediction": list(CLASSES.values())[int(control_scores.argmax())],
                           "word_minus_anagram": float(real_scores[i] - real[i] @ permutation),
                           "shuffled_word_minus_anagram": float(control_scores[i] - shuffled[i] @ permutation)})
    for record in probes:
        test_font = record["font"]
        centroids = torch.stack([torch.stack([printed_states[name, font] for font in variants
                                              if font != test_font]).mean(0) for name in CLASSES.values()])
        matching = torch.nn.functional.cosine_similarity(centroids, printed_states[record["word"], test_font])
        record["trained_visual_prediction"] = list(CLASSES.values())[int(matching.argmax())]
    save(directory / "reverse.json", {"reverse": reverse, "printed_words": probes,
                                      "word_readout_photo_control": photo_control})


def answer_format(root):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = root / "grounded"
    tokenizer = AutoTokenizer.from_pretrained(root / "pythia")
    model = AutoModelForCausalLM.from_pretrained(root / "pythia", dtype=torch.float32,
                                                attn_implementation="eager").eval().requires_grad_(False)
    _, fit = calibration(root)
    lm_mid = np.load(root / "lm_mid.npy").mean(0)
    vision = np.load(root / "vit.npy").mean(0)
    records = read_json(directory / "photos_tiny.json")
    gradients = np.load(directory / "photos_tiny.npy")
    contrasts = np.load(directory / "photos_tiny_contrast.npy")
    mapping = mappings(vision[fit], lm_mid[fit])
    layer = model.gpt_neox.layers[core.LM_MID]
    scale = read_json(root / "within/lm_evaluation.json")["scale"]
    tokens = [tokenizer.encode(" " + name, add_special_tokens=False)[0] for name in CLASSES.values()]

    @torch.no_grad()
    def run(prompt, direction=None, amplitude=1.0, position=slice(16, None)):
        ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)])

        def inject(_m, _a, output):
            state = output[0].clone()
            state[:, position] += amplitude * scale * direction
            return (state, *output[1:])

        if direction is None:
            return model(ids, use_cache=False).logits[0, -1]
        with core.hook(layer, inject):
            return model(ids, use_cache=False).logits[0, -1]

    def measures(logits, label):
        chosen = int(logits[tokens].argmax())
        target = logits[tokens[list(CLASSES.values()).index(label)]]
        return {"choice": list(CLASSES.values())[chosen], "rank": 1 + int((logits > target).sum())}

    cases = []
    raw = run(CLOZE)
    for photo, vector, contrast in zip(records, gradients, contrasts):
        label = CLASSES[photo["class"]]
        predicted = photo["normalized_label"] or photo["predicted_label"].split(",")[0]
        real = project(vector, mapping)
        shuffled = project(vector, mapping, shuffled=True)
        real_contrast = project(contrast, mapping, center=False)
        shuffled_contrast = project(contrast, mapping, shuffled=True, center=False)
        case = {"row": photo["row"], "label": label, "predicted_by_vision": predicted,
                "contrast_rival": CLASSES[photo["contrast_rival"]],
                "no_patch": measures(raw, label),
                "text_label": measures(run(f"The image classifier says the picture shows: {predicted}.\n\n"
                                           + CLOZE), label),
                "patches": {}}
        for name, patch_positions in (("span", slice(16, None)), ("last", slice(-1, None))):
            for amplitude in (0.25, 0.5, 1.0, 2.0):
                case["patches"][f"{name}_{amplitude:g}"] = {
                    "rotation": measures(run(CLOZE, real, amplitude, patch_positions), label),
                    "shuffled": measures(run(CLOZE, shuffled, amplitude, patch_positions), label),
                    "contrast": measures(run(CLOZE, real_contrast, amplitude, patch_positions), label),
                    "shuffled_contrast": measures(
                        run(CLOZE, shuffled_contrast, amplitude, patch_positions), label),
                }
        cases.append(case)
    save(directory / "answer_format.json", {"prompt": CLOZE, "cases": cases})


def summarize(root):
    directory = root / "grounded"
    forward = read_json(directory / "forward.json")
    reverse = read_json(directory / "reverse.json")
    forward["class_labels"] = CLASSES
    forward["classifier_aliases"] = ALIASES
    _, fit = calibration(root)
    forward["fit_indices"] = fit
    forward["photo_dataset"] = {
        "source": "https://huggingface.co/datasets/zh-plus/tiny-imagenet",
        "split": "valid",
        "parquet_sha256": "fc85b521b6ee9506df978a65ba46cf869133ae27a3f63e029ffabd78ce268640",
    }
    forward["pinned_deit_small"] = "facebook/deit-small-patch16-224@164deee347853469b97442b3817f22eece80c7e3"
    forward["cue_donor"] = read_json(directory / "cues.json")
    forward["cloze_diagnostic"] = read_json(directory / "answer_format.json")
    save(Path("outputs/results_jspace_grounded.json"), {**forward, **reverse})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=core.ROOT)
    parser.add_argument("--stage", choices=("tiny", "small", "size_lens", "text", "reverse", "cloze", "summarize"),
                        required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "size_lens":
        from jspace_within_modal import vit_lens
        vit_lens(args.checkpoint_dir, depth=core.VIT_LATE, subset=False)
    elif args.stage in ("tiny", "small"):
        vision_inputs(args.checkpoint_dir, size=args.stage)
    else:
        stages = {"text": text_run, "reverse": reverse_and_words, "cloze": answer_format,
                  "summarize": summarize}
        stages[args.stage](args.checkpoint_dir)


if __name__ == "__main__":
    main()
