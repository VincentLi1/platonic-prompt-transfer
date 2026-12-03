"""Measure logit spillover and test targeted projection in the grounded pilot."""
import argparse
from pathlib import Path

import numpy as np
import torch

import jspace_grounded as grounded
import jspace_replication as core


def fit_maps(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    a_mean, b_mean = a.mean(0), b.mean(0)
    x, y = a - a_mean, b - b_mean

    def ridge(k, x, y):
        gram = x @ x.T
        return x.T @ np.linalg.solve(gram + k * np.trace(gram) / len(gram) * np.eye(len(gram)), y)

    order = np.random.default_rng(core.SEED).permutation(len(x))
    train, valid = order[:int(0.8 * len(x))], order[int(0.8 * len(x)):]
    xt, yt = a[train] - a[train].mean(0), b[train] - b[train].mean(0)
    xv, yv = a[valid] - a[train].mean(0), b[valid] - b[train].mean(0)
    penalty = max((0.01, 0.1, 1.0, 10.0), key=lambda k: float(
        (core.unit_rows(xv @ ridge(k, xt, yt)) * core.unit_rows(yv)).sum(1).mean()))

    def spectrum(data):
        u, s, vt = np.linalg.svd(data, full_matrices=False)
        use = s > s[0] * 1e-7
        s = s[use]
        damp = np.sqrt(s**2 + 0.1 * np.mean(s**2))
        return (u[:, use] * (s / damp)), vt[use], damp

    wx, vx, sx = spectrum(x)
    wy, vy, sy = spectrum(y)
    rotation_w = (vx.T / sx) @ core.rotation(wx, wy) @ (sy[:, None] * vy)
    return a_mean, {"rotation": core.rotation(x, y), "ridge": ridge(penalty, x, y),
                    "whitened": rotation_w, "shuffled": core.rotation(x, y[order])}, penalty


def unit(vector):
    return vector / vector.norm().clamp_min(1e-10)


def basis(matrix):
    _, s, vt = torch.linalg.svd(matrix, full_matrices=False)
    return vt[s > s[0] * 1e-6]


def run(root, *, task_calibrated=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = root / "grounded"
    model = AutoModelForCausalLM.from_pretrained(root / "pythia", dtype=torch.float32,
                                                attn_implementation="eager").eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(root / "pythia")
    layer = model.gpt_neox.layers[core.LM_MID]
    concepts, fit = grounded.calibration(root)
    lm = np.load(root / "lm_mid.npy").mean(0)
    vision = np.load(root / "vit.npy").mean(0)
    average, maps, penalty = fit_maps(vision[fit], lm[fit])
    gradients = np.load(directory / "photos_tiny.npy")
    photos = grounded.read_json(directory / "photos_tiny.json")
    scale = grounded.read_json(root / "within/lm_evaluation.json")["scale"]
    names = tuple(grounded.CLASSES.values())
    labels = [tokenizer.encode(" " + word, add_special_tokens=False)[0] for word in names]
    results = {"ridge_penalty": penalty, "anchor_count": len(fit), "by_prompt": {}}

    def encode(prompt):
        return torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)])

    def decode(index):
        return tokenizer.decode([int(index)])

    for prompt in (grounded.QUESTION, grounded.CLOZE):
        if task_calibrated and prompt != grounded.CLOZE:
            continue
        ids = encode(prompt)
        captured = {}

        def capture(_m, _a, out):
            captured["h"] = out[0].detach().requires_grad_(True)
            return (captured["h"], *out[1:])

        with core.hook(layer, capture):
            z = model(ids, use_cache=False).logits[0, -1]
        base = z.detach()
        outside = torch.ones(len(base), dtype=torch.bool)
        outside[labels] = False
        nuisance = base.masked_fill(~outside, -torch.inf).topk(8).indices.tolist()

        def jacobian(tokens):
            return torch.stack([torch.autograd.grad(z[t], captured["h"], retain_graph=True)[0][0, -1]
                                for t in tokens])

        j_label = jacobian(labels)
        j_nuisance = jacobian(nuisance)
        j_logp = torch.stack([torch.autograd.grad(z[t] - z.logsumexp(0), captured["h"],
                                                retain_graph=True)[0][0, -1] for t in labels])
        j_task = basis(j_label - j_label.mean(0))
        j_spill = basis(j_nuisance - j_label.mean(0))
        if task_calibrated:
            anchor_ids = [concepts[i]["token"] for i in fit]
            task_jacobians = core.grad_rows(z[anchor_ids] - z.logsumexp(0), captured["h"],
                                           slice(-1, None), batch_size=8)
            task_mean, task_maps, task_penalty = fit_maps(vision[fit], task_jacobians)
            results["task_ridge_penalty"] = task_penalty
        del z, captured

        @torch.no_grad()
        def steer(vector=None, position=slice(-1, None), prompt_ids=ids):
            if vector is None:
                return model(prompt_ids, use_cache=False).logits[0, -1]

            def patch(_m, _a, out):
                next_h = out[0].clone()
                next_h[:, position] += scale * vector
                return (next_h, *out[1:])

            with core.hook(layer, patch):
                return model(prompt_ids, use_cache=False).logits[0, -1]

        def stats(logits, name_index):
            label = labels[name_index]
            target = logits[label]
            other_logits = logits.clone()
            other_logits[label] = -torch.inf
            top_other = int(other_logits.argmax())
            outside_change = (logits - base)[outside]
            return {"target_logit": float(target), "target_logp": float(target - logits.logsumexp(0)),
                    "rank": int((logits > target).sum()) + 1,
                    "top_token": decode(logits.argmax()),
                    "choice": names[int(logits[labels].argmax())],
                    "top_other": decode(top_other), "top_other_logit": float(logits[top_other]),
                    "margin_over_top_other": float(target - logits[top_other]),
                    "outside_log_partition_change": float(logits[outside].logsumexp(0) -
                                                           base[outside].logsumexp(0)),
                    "p95_off_target_logit_change": float(torch.quantile(outside_change, 0.95))}

        rows = []
        for photo, gradient in zip(photos, gradients):
            name = grounded.CLASSES[photo["class"]]
            pred = photo["normalized_label"] or photo["predicted_label"].split(",")[0]
            name_index = names.index(name)
            projected = {key: unit(torch.tensor((gradient - average) @ m, dtype=torch.float32))
                         for key, m in maps.items()}
            rot = projected["rotation"]
            if task_calibrated:
                scores = {"baseline": base, "generic_rotation": steer(rot),
                          "gold_native": steer(unit(j_logp[name_index]))}
                choices = {}
                for key, matrix in task_maps.items():
                    direction = unit(torch.tensor((gradient - task_mean) @ matrix, dtype=torch.float32))
                    scores[f"task_{key}"] = steer(direction)
                    choice = int((j_logp @ direction).argmax())
                    scores[f"native_from_task_{key}"] = steer(unit(j_logp[choice]))
                    choices[key] = names[choice]
                rows.append({"row": photo["row"], "label": name, "source_label": pred,
                             "task_nominations": choices,
                             "variants": {key: stats(logits, name_index) for key, logits in scores.items()}})
                continue
            in_task = (j_task @ rot) @ j_task
            out_spill = rot - (j_spill @ rot) @ j_spill
            scores = {"baseline": base, "rotation_span": steer(rot, slice(16, None)),
                      "typed_label": steer(prompt_ids=encode(f"The image classifier says the picture shows: {pred}.\n\n" + prompt))}
            scores.update({key: steer(value) for key, value in projected.items()})
            for key, direction in (("task_subspace", in_task), ("task_subspace_unit", unit(in_task)),
                                   ("suppress_top8", unit(out_spill)),
                                   ("native_oracle", unit(j_logp[name_index]))):
                scores[key] = steer(direction)
            restored = base.clone()
            delta = scores["rotation"][labels] - base[labels]
            gauge = scores["rotation"][outside].logsumexp(0) - base[outside].logsumexp(0)
            restored[labels] += delta - gauge
            scores["outside_logits_frozen"] = restored
            candidates = {
                "donor_label": names.index(pred) if pred in names else None,
                "mapped_logp_gain": int(scores["rotation"][labels].sub(base[labels]).argmax()),
                "mapped_first_order": int((j_logp @ rot).argmax()),
                "shuffled_logp_gain": int(scores["shuffled"][labels].sub(base[labels]).argmax()),
                "shuffled_first_order": int((j_logp @ projected["shuffled"]).argmax()),
            }
            for method, candidate in candidates.items():
                scores[f"native_from_{method}"] = base if candidate is None else steer(unit(j_logp[candidate]))
            for amplitude in (0.25, 0.5, 2, 4, 8):
                scores[f"rotation_strength_{amplitude:g}"] = steer(amplitude * rot)
                scores[f"rotation_span_strength_{amplitude:g}"] = steer(amplitude * rot, slice(16, None))
            rows.append({"row": photo["row"], "label": name, "source_label": pred,
                         "gradient_targets": {method: names[i] if i is not None else None
                                              for method, i in candidates.items()},
                         "task_fraction_of_rotation_norm": float(in_task.norm()),
                         "variants": {key: stats(logits, name_index) for key, logits in scores.items()}})
        results["by_prompt"][prompt] = {"nuisance_tokens": [decode(t) for t in nuisance], "cases": rows}
        print(f"Diagnosed {len(rows)} cases on {prompt[-40:]!r}", flush=True)
    filename = "results_jspace_task_calibrated.json" if task_calibrated else "results_jspace_mapping_diagnostic.json"
    path = Path("outputs") / filename
    grounded.save(path, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=core.ROOT)
    parser.add_argument("--stage", choices=("diagnose", "task_calibrated"), default="diagnose")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.checkpoint_dir, task_calibrated=args.stage == "task_calibrated")
