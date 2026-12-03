"""Budgeted bidirectional replication of Murphy and Brostow (2611.33304)."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch


ROOT = Path("work/jspace")
SEED = 261133304
N_TRAIN, N_TEST = 160, 24
N_TEXT_CAL, N_TEXT_TEST = 8, 6
N_IMAGE_CAL, N_IMAGE_TEST = 8, 12
LM_LATE, LM_MID, VIT_LATE = 9, 5, 7  # zero-based block outputs


@contextmanager
def hook(module, fn, *, pre=False):
    handle = (module.register_forward_pre_hook(fn, with_kwargs=True)
              if pre else module.register_forward_hook(fn))
    try:
        yield
    finally:
        handle.remove()


def choose_concepts(tokenizer, root):
    from nltk.corpus import wordnet as wn
    from nltk.stem import PorterStemmer

    classes = json.loads((root / "imagenet_class_index.json").read_text())
    stemmer = PorterStemmer()
    rows, seen = [], set()
    for class_id, (wnid, _) in classes.items():
        synset = wn.synset_from_pos_and_offset("n", int(wnid[1:]))
        for word in synset.lemma_names():
            ids = tokenizer.encode(" " + word, add_special_tokens=False)
            stem = stemmer.stem(word)
            if len(ids) == 1 and word.isascii() and word.isalpha() and word.islower() and len(word) >= 3 and stem not in seen:
                token = ids[0]
                rows.append({"id": int(class_id), "synset": wnid, "word": word, "token": token, "stem": stem})
                seen.add(stem)
                break
    rng = random.Random(SEED)
    rng.shuffle(rows)
    test, possible = rows[:N_TEST], rows[N_TEST:]
    excluded = set()
    for row in test:
        node = wn.synset_from_pos_and_offset("n", int(row["synset"][1:]))
        excluded.update(s.offset() for s in [node, *node.hypernyms(), *node.hyponyms(),
                                            *node.instance_hypernyms(), *node.instance_hyponyms()])
    fit = [r for r in possible if int(r["synset"][1:]) not in excluded][:N_TRAIN]
    assert len(fit) == N_TRAIN
    return fit + test


def get_text(tokenizer, root):
    import pyarrow.parquet as pq

    lines = pq.read_table(root / "wikitext.parquet", columns=["text"])["text"].to_pylist()
    starts = list(range(0, len(lines) - 16, 16))
    random.Random(SEED + 1).shuffle(starts)
    records = []
    for start in starts:
        text = "\n".join(lines[start:start + 16])
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= 128:
            records.append((start, ids[:128]))
        if len(records) == N_TEXT_CAL + N_TEXT_TEST:
            break
    assert len(records) == N_TEXT_CAL + N_TEXT_TEST
    return records


def image_inputs(root):
    from PIL import Image, ImageOps

    config = json.loads((root / "deit/preprocessor_config.json").read_text())
    rows = json.loads((root / "image_rows.json").read_text())[:N_IMAGE_CAL + N_IMAGE_TEST]
    pixels = []
    for row in rows:
        with Image.open(root / f"images/{row}.jpg") as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
            image = ImageOps.fit(image, (224, 224), method=Image.Resampling.BICUBIC)
            array = np.array(image, dtype=np.float32) / 255
            pixels.append(torch.tensor((array - np.array(config["image_mean"], dtype=np.float32))
                          / np.array(config["image_std"], dtype=np.float32)).permute(2, 0, 1))
    return rows, pixels


def grad_rows(scores, hidden, source_slice, batch_size=8):
    """Batch vector–Jacobian products, then reduce over source positions."""
    rows = []
    for start in range(0, len(scores), batch_size):
        stop = min(start + batch_size, len(scores))
        basis = torch.zeros(stop - start, len(scores), dtype=scores.dtype)
        basis[torch.arange(stop - start), torch.arange(start, stop)] = 1
        (grad,) = torch.autograd.grad(scores, hidden, basis, is_grads_batched=True,
                                      retain_graph=stop < len(scores))
        rows.append(grad[:, 0, source_slice].mean(dim=1).detach().numpy())
    return np.concatenate(rows)


def lm_worker(root):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root / "pythia")
    model = AutoModelForCausalLM.from_pretrained(root / "pythia", dtype=torch.float32,
                                                attn_implementation="eager").eval().requires_grad_(False)
    rows = choose_concepts(tokenizer, root)
    (root / "concepts.json").write_text(json.dumps(rows, indent=2) + "\n")
    texts = get_text(tokenizer, root)
    (root / "texts.json").write_text(json.dumps(texts) + "\n")
    compute_lm_lenses(root, model, rows, texts)


def compute_lm_lenses(root, model, rows, texts):
    readout = model.embed_out.weight[[r["token"] for r in rows]] * model.gpt_neox.final_layer_norm.weight
    readout = readout - readout.mean(dim=-1, keepdim=True)
    for label, depth in (("lm_late", LM_LATE), ("lm_mid", LM_MID)):
        samples = []
        for idx, (_, ids) in enumerate(texts[:N_TEXT_CAL]):
            states = {}

            def start(_m, _inp, output):
                hidden = output[0].detach().requires_grad_(True)
                states["early"] = hidden
                return (hidden, *output[1:])

            def finish(_m, args, _kwargs):
                states["final"] = args[0]

            with hook(model.gpt_neox.layers[depth], start), hook(model.gpt_neox.final_layer_norm, finish, pre=True):
                model.gpt_neox(torch.tensor([ids]), use_cache=False)
            # Causality makes the sum over all readout positions equal to the
            # sum over same-or-later readouts for each source position.
            scores = readout @ states["final"][0].sum(dim=0)
            samples.append(grad_rows(scores, states["early"], slice(None)))
            print(f"{label}: calibration passage {idx+1}/{N_TEXT_CAL}", flush=True)
        np.save(root / f"{label}.npy", np.asarray(samples))
    np.save(root / "lm_static.npy", readout.detach().numpy())


def vit_worker(root):
    from transformers import ViTForImageClassification

    model = ViTForImageClassification.from_pretrained(root / "deit", attn_implementation="eager").eval().requires_grad_(False)
    concepts = json.loads((root / "concepts.json").read_text())
    classes = [r["id"] for r in concepts]
    _, images = image_inputs(root)
    samples = []
    for idx, pixels in enumerate(images[:N_IMAGE_CAL]):
        states = {}

        def start(_m, _inp, output):
            hidden = output.detach().requires_grad_(True)
            states["early"] = hidden
            return hidden

        with hook(model.vit.encoder.layer[VIT_LATE], start):
            logits = model(pixels[None, :]).logits
        samples.append(grad_rows(logits[0, classes], states["early"], slice(1, None)))
        print(f"vit: calibration image {idx+1}/{N_IMAGE_CAL}", flush=True)
    np.save(root / "vit.npy", np.asarray(samples))
    np.save(root / "vit_static.npy", model.classifier.weight[classes].detach().numpy())


def rotation(x, y):
    u, singular, vt = np.linalg.svd(x.T @ y, full_matrices=False)
    keep = singular > singular[0] * 1e-7
    return u[:, keep] @ vt[keep]


def unit_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_directions(source, target, n_train=N_TRAIN):
    a, b = source[:n_train], target[:n_train]
    za, zb = a - a.mean(0), b - b.mean(0)
    held = source[n_train:] - a.mean(0)

    def ridge(x, y, l2):
        gram = x @ x.T
        return x.T @ np.linalg.solve(gram + l2 * np.trace(gram) / len(x) * np.eye(len(x)), y)

    # Choose ridge penalty using a validation split within the fitting concepts.
    penalties = (0.01, 0.1, 1.0, 10.0)
    split = int(n_train * 0.8)
    x, y = a[:split] - a[:split].mean(0), b[:split] - b[:split].mean(0)
    valid_a, valid_b = a[split:] - a[:split].mean(0), b[split:] - b[:split].mean(0)
    best = max(penalties, key=lambda l2: (unit_rows(valid_a @ ridge(x, y, l2)) * unit_rows(valid_b)).sum(axis=1).mean())
    rng = np.random.default_rng(SEED)
    directions = {"rotation": held @ rotation(za, zb), "ridge": held @ ridge(za, zb, best),
                  "shuffled": held @ rotation(za, zb[rng.permutation(len(zb))]),
                  "random": rng.normal(size=(len(held), b.shape[-1])),
                  "self": target[n_train:] - b.mean(0)}
    return {k: unit_rows(v).astype(np.float32) for k, v in directions.items()}, best


def offdiag_cosine(x):
    x = x - x.mean(0)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    k = x @ x.T
    np.fill_diagonal(k, 0)
    return k


def debiased_cka(x, y):
    def ucenter(k):
        n = len(k)
        rows = k.sum(axis=1) / (n - 2)
        k = k - rows[:, None] - rows[None, :] + k.sum() / ((n - 1) * (n - 2))
        np.fill_diagonal(k, 0)
        return k

    a, b = ucenter(offdiag_cosine(x)), ucenter(offdiag_cosine(y))
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def metrics(logits, baseline, targets):
    shift = logits - baseline
    target = torch.tensor(targets)
    ix = torch.arange(len(targets))
    goal = logits[ix, :, target]
    base = baseline[0, :, target].T
    relative = (goal - base - shift.mean(dim=-1)) * logits.shape[-1] / (logits.shape[-1] - 1)
    return {
        "lift": relative.mean(dim=1).tolist(),
        "base_rank": (1 + (baseline.expand_as(logits) > base[..., None]).sum(dim=-1)).float().mean(dim=1).tolist(),
        "rank": (1 + (logits > goal[..., None]).sum(dim=-1)).float().mean(dim=1).tolist(),
        "top5": ((logits > goal[..., None]).sum(dim=-1) < 5).float().mean(dim=1).tolist(),
    }


@torch.inference_mode()
def evaluate(root, kind, *, within=False):
    from transformers import AutoModelForCausalLM, ViTForImageClassification

    concepts = json.loads((root / "concepts.json").read_text())
    indices = (json.loads((root / "within/indices.json").read_text())
               if within else list(range(len(concepts))))
    n_train = sum(i < N_TRAIN for i in indices)
    held_indices = indices[n_train:]
    held_concepts = [concepts[i] for i in held_indices]
    vectors = {k: np.load(root / f"{k}.npy").mean(0).astype(np.float64)
               for k in ("lm_late", "lm_mid", "vit")}
    source_key, target_key = ("lm_late", "vit") if kind == "vit" else ("vit", "lm_mid")
    directions, alpha = fit_directions(vectors[source_key][indices], vectors[target_key][indices], n_train)
    if within:
        donor = np.load(root / f"within/{kind}.npy").mean(0).astype(np.float64)
        same_modal, _ = fit_directions(donor, vectors[target_key][indices], n_train)
        directions.update({f"within_{k}": same_modal[k] for k in ("rotation", "shuffled")})
    else:
        keys = ("lm_static", "vit_static") if kind == "vit" else ("vit_static", "lm_static")
        sa, sb = [np.load(root / f"{key}.npy").astype(np.float64) for key in keys]
        sa -= sa[:N_TRAIN].mean(0)
        sb -= sb[:N_TRAIN].mean(0)
        directions["static_rotation"] = unit_rows(sa[N_TRAIN:] @ rotation(sa[:N_TRAIN], sb[:N_TRAIN])).astype(np.float32)
    captures = []
    if kind == "vit":
        worker = ViTForImageClassification.from_pretrained(root / "deit", attn_implementation="eager").eval()
        blocks = worker.vit.encoder.layer
        start_index = VIT_LATE + 1
        _, images = image_inputs(root)
        inputs = [v[None] for v in images[N_IMAGE_CAL:]]
        targets = [c["id"] for c in held_concepts]
        source_slice = slice(1, None)

        def forward(value):
            return worker(value).logits[:, None, :]

        def suffix(value, _kwargs):
            for block in blocks[start_index:]:
                value = block(value)
            return worker.classifier(worker.vit.layernorm(value)[:, :1])

    else:
        worker = AutoModelForCausalLM.from_pretrained(root / "pythia", dtype=torch.float32,
                                                     attn_implementation="eager").eval()
        blocks = worker.gpt_neox.layers
        start_index = LM_MID + 1
        inputs = [torch.tensor([ids]) for _, ids in json.loads((root / "texts.json").read_text())[N_TEXT_CAL:]]
        targets = held_indices
        words = worker.embed_out.weight[[c["token"] for c in concepts]]
        source_slice = slice(16, None)

        def forward(value):
            return worker.gpt_neox(value, use_cache=False).last_hidden_state[:, 16:] @ words.T

        def suffix(value, kwargs):
            for block in blocks[start_index:]:
                value = block(value, **kwargs)[0]
            return worker.gpt_neox.final_layer_norm(value)[:, 16:] @ words.T

    def save(_module, args, kwargs):
        captures.append((args[0], kwargs))

    with hook(blocks[start_index], save, pre=True):
        baselines = [forward(value) for value in inputs]
    center = torch.cat([h[:, source_slice] for h, _ in captures], dim=1).mean(dim=(0,1))
    states = torch.cat([h[:, source_slice] for h, _ in captures], dim=1)
    scale = (states if kind == "vit" else states-center).norm(dim=-1).median().item()
    all_metrics = {}
    for context, (hidden, kwargs) in enumerate(captures):
        baseline = suffix(hidden, kwargs)
        torch.testing.assert_close(baseline, baselines[context], atol=1e-5, rtol=1e-5)
        for label, directions_for_model in directions.items():
            records = {}
            for start in range(0, len(targets), 8):
                vectors_t = torch.tensor(directions_for_model[start:start+8])
                patched = hidden.expand(len(vectors_t), -1, -1).clone()
                patched[:, source_slice] += scale * vectors_t[:, None, :]
                patch = suffix(patched, kwargs)
                current = metrics(patch, baseline, targets[start:start+8])
                for name, m in current.items():
                    records.setdefault(name, []).extend(m)
            all_metrics.setdefault(label, []).append(records)
        print(f"{kind}: scored held-out input {context+1}/{len(captures)}", flush=True)
    payload = {"input_count": len(captures), "classes": held_concepts, "ridge_penalty": alpha,
               "scale": scale, "per_input": all_metrics}
    destination = root / "within" if within else root
    (destination / f"{kind}_evaluation.json").write_text(json.dumps(payload, indent=2) + "\n")


def summarize(root):
    vectors = {k: np.load(root / f"{k}.npy").mean(0).astype(np.float64)
               for k in ("lm_late", "lm_mid", "vit")}
    vectors.update({k: np.load(root / f"{k}.npy").astype(np.float64) for k in ("lm_static", "vit_static")})
    full = {"concepts": json.loads((root/"concepts.json").read_text()), "fit_classes": N_TRAIN,
            "alignment": {}, "directions": {}}
    full["provenance"] = {
        "seed": SEED,
        "pythia": "EleutherAI/pythia-160m@50f5173d932e8e61f858120bcb800b97af589f46",
        "deit": "facebook/deit-tiny-patch16-224@b3428f18dcc7b543470d07f14b4a4157815d1880",
        "text_source": "Salesforce/wikitext / wikitext-103-raw-v1 / test",
        "text_parquet_sha256": hashlib.sha256((root / "wikitext.parquet").read_bytes()).hexdigest(),
        "text_calibration_rows": [r[0] for r in json.loads((root / "texts.json").read_text())[:N_TEXT_CAL]],
        "text_evaluation_rows": [r[0] for r in json.loads((root / "texts.json").read_text())[N_TEXT_CAL:]],
        "image_source": "timm/mini-imagenet / default / validation",
        "image_calibration_rows": json.loads((root / "image_rows.json").read_text())[:N_IMAGE_CAL],
        "image_evaluation_rows": json.loads((root / "image_rows.json").read_text())[N_IMAGE_CAL:N_IMAGE_CAL+N_IMAGE_TEST],
        "layers_zero_indexed": {"lm_late": LM_LATE, "lm_mid": LM_MID, "vit": VIT_LATE},
        "precision": "FP32 CPU",
    }
    for kind, source, target in (("vit", "lm_late", "vit"), ("lm", "vit", "lm_mid")):
        rng = np.random.default_rng(SEED)
        a, b = vectors[source], vectors[target]
        full["alignment"][kind] = {"jspace_cka": debiased_cka(a,b),
                                   "shuffled_cka": debiased_cka(a,b[rng.permutation(len(b))]),
                                   "static_cka": debiased_cka(vectors["lm_static"], vectors["vit_static"])}
        payload = json.loads((root / f"{kind}_evaluation.json").read_text())
        averages = {}
        for label, records in payload["per_input"].items():
            means = {k: float(np.mean([r[k] for r in records])) for k in records[0]}
            lift = np.asarray([r["lift"] for r in records])
            # Resample input and class axes separately to preserve the crossed design.
            samples = [lift[rng.integers(len(lift),size=len(lift))][:,rng.integers(lift.shape[1],size=lift.shape[1])].mean()
                       for _ in range(2000)]
            averages[label] = {**means, "lift_ci95": np.quantile(samples,[.025,.975]).tolist()}
        payload["averages"] = averages
        difference = np.asarray([r["lift"] for r in payload["per_input"]["rotation"]]) - np.asarray(
            [r["lift"] for r in payload["per_input"]["shuffled"]])
        samples = [difference[rng.integers(len(difference),size=len(difference))][:,
                   rng.integers(difference.shape[1],size=difference.shape[1])].mean() for _ in range(2000)]
        payload["rotation_minus_shuffled"] = {"lift": float(difference.mean()),
                                              "ci95":np.quantile(samples,[.025,.975]).tolist()}
        full["directions"][kind] = payload
        print(kind, json.dumps(averages), flush=True)
    path = Path("outputs/results_jspace_replication.json")
    path.write_text(json.dumps(full, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("lm_lens", "vit_lens", "eval_lm", "eval_vit", "summarize"))
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    os.environ.setdefault("NLTK_DATA", str(args.checkpoint_dir / "nltk_data"))
    if args.stage == "lm_lens":
        lm_worker(args.checkpoint_dir)
    elif args.stage == "vit_lens":
        vit_worker(args.checkpoint_dir)
    elif args.stage.startswith("eval_"):
        evaluate(args.checkpoint_dir, args.stage[5:])
    else:
        summarize(args.checkpoint_dir)


if __name__ == "__main__":
    main()
