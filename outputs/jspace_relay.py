"""Compare DeiT-to-text directly and via a nonlinear Qwen3-VL relay."""
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
from jspace_qwen_vl import PHOTOS, PROMPTS, ROOT, Runner, examples, fit_map, load_json, numpy, save


ENTRY, EXIT = 1, 2
EXCLUDED = {101, 385, 436, 511, 547, 609, 654, 656, 705, 751, 820, 874,
            472, 510, 554, 576, 628, 780, 814}


def anchors(root, donor="tiny"):
    rows = load_json(root.parent / "concepts.json")
    idx = [i for i, row in enumerate(rows[:160])
           if row["id"] not in PHOTOS and row["id"] not in EXCLUDED and row["word"] not in PHOTOS.values()][:64]
    words = [rows[i]["word"] for i in idx]
    file = root.parent / "vit.npy" if donor == "tiny" else root.parent / "grounded/vit_small.npy"
    gradients = np.load(file).mean(0)[idx]
    return words, gradients


def source_data(root, donor="tiny"):
    directory = root.parent / "grounded"
    return load_json(directory / f"photos_{donor}.json"), np.load(directory / f"photos_{donor}.npy")


def fit_affine(x, y, method="rotation"):
    x_mean, y_mean = x.mean(0), y.mean(0)
    shuffled = method == "shuffled"
    if method == "ridge":
        map_type = "ridge"
    else:
        map_type = "rotation"
    matrix = fit_map(x - x_mean, y - y_mean, shuff=shuffled, method=map_type)
    return lambda value: (value - x_mean) @ matrix + y_mean


def bridge(root, size="2b", donor="tiny"):
    runner = Runner(root / size, vision=True)
    words, source = anchors(root, donor)
    base = runner.extract("photo")
    base_vectors = runner.vectors(base)
    prefix = "relay" if size == "2b" else f"relay_{size}"
    reference_file = root / f"{prefix}_intermediate.npz"
    if donor != "tiny" and reference_file.exists():
        with np.load(reference_file) as reference:
            typed = reference["typed"]
    else:
        typed = np.stack([runner.vectors(runner.extract("photo", word=word)) - base_vectors for word in words])
    photos = examples(root)
    records, source_vectors = source_data(root, donor)
    pilot = load_json(root / f"{size}_pilot.json")["photo"]
    if [case["row"] for case in photos] != [case["row"] for case in pilot]:
        raise ValueError("The relay and Qwen vision pilot must use the same photo rows")
    native = np.load(root / f"{size}_vectors.npz")["photo"][:, EXIT]
    print(f"Captured {len(words)} {size} anchors for {donor} DeiT", flush=True)
    variants = ("rotation", "ridge", "shuffled")
    first = {kind: fit_affine(source, typed[:, ENTRY], kind) for kind in variants}
    relay = {variant: [] for variant in variants}
    entry = {variant: [] for variant in variants}
    bridge_scores = []
    for case, pred, source_vec, direct in zip(photos, records, source_vectors, pilot):
        expected = case["word"]
        observed = {"row": case["row"], "label": expected, "deit_class": pred["predicted_label"],
                    "deit_coarse": pred["normalized_label"],
                    "no_image": direct["no_image"], "image_visible": direct["direct"]}
        for key, map_first in first.items():
            transferred = map_first(source_vec)
            # The intermediate layers are recomputed with the patch in a text-only Qwen3-VL prompt.
            state = runner.patched_hidden(base, ENTRY, transferred, stop=runner.depths[EXIT])
            relay[key].append(numpy(state[0, -1]) - base_vectors[EXIT])
            entry[key].append(transferred)
            logits = runner.logits(runner.advance(state, base[2], base[3], start=runner.depths[EXIT]))
            observed[key] = runner.score(logits, expected, PHOTOS.values())
        bridge_scores.append(observed)
    data = {"typed": typed, "native": np.asarray(native)}
    data.update({f"relay_{k}": np.asarray(v) for k, v in relay.items()})
    data.update({f"entry_{k}": np.asarray(v) for k, v in entry.items()})
    if donor != "tiny":
        prefix = f"{prefix}_{donor}"
    np.savez(root / f"{prefix}_intermediate.npz", **data)
    save(root / f"{prefix}_bridge.json", {"layers": runner.depths, "rows": bridge_scores,
                                          "mlx_peak_bytes": mx.get_peak_memory()})


def receive_for_prompt(root, runner, task):
    base = runner.extract(task)
    base_vector = runner.vectors(base)[EXIT]
    words, source = anchors(root)
    bridge_data = np.load(root / "relay_intermediate.npz")
    visible_vl = load_json(root / "2b_pilot.json")["photo"]
    text = np.stack([runner.vectors(runner.extract(task, word=w))[EXIT] - base_vector for w in words])
    source_rows, photo_vectors = source_data(root)
    def fit(x, *, method="rotation"):
        return fit_affine(x, text, method)

    variants = ("rotation", "ridge", "shuffled")
    direct = {kind: fit(source, method=kind) for kind in variants}
    second = {kind: fit(bridge_data["typed"][:, EXIT], method=kind) for kind in ("rotation", "ridge")}
    bypass = fit(bridge_data["typed"][:, ENTRY])
    cases = []
    for i, (photo, donor_v) in enumerate(zip(source_rows, photo_vectors)):
        expected = PHOTOS[photo["class"]]
        source_word = photo["normalized_label"] or photo["predicted_label"].split(",")[0]
        if visible_vl[i]["row"] != photo["row"]:
            raise ValueError("Qwen-VL and DeiT used different photo rows")
        qwen_result = visible_vl[i]["direct"]
        qwen_label = qwen_result.get("short_generation", qwen_result["top_piece"]).split("\n")[0].strip()
        text_deit = runner.extract(task, word=source_word)
        text_oracle = runner.extract(task, word=expected)
        conditions = {"no_image": base[1],
                      "deit_label_text": text_deit[1], "ground_truth_text": text_oracle[1],
                      "qwen_reads_image_label_text": runner.extract(task, word=qwen_label)[1]}
        vectors = {f"direct_{kind}": m(donor_v) for kind, m in direct.items()}
        for kind in variants:
            second_map = second["ridge"] if kind == "ridge" else second["rotation"]
            vectors[f"relay_{kind}"] = second_map(bridge_data[f"relay_{kind}"][i])
        vectors["linear_bypass"] = bypass(bridge_data["entry_rotation"][i])
        vectors["qwen_reads_image_then_relay"] = second["rotation"](bridge_data["native"][i])
        vectors["deit_label_state"] = runner.vectors(text_deit)[EXIT] - base_vector
        vectors["ground_truth_state"] = runner.vectors(text_oracle)[EXIT] - base_vector
        conditions.update({name: runner.patch(base, EXIT, v) for name, v in vectors.items()})
        cases.append({"row": photo["row"], "label": expected, "deit_label": source_word,
                      "qwen_visual_answer": qwen_label,
                      "scores": {k: runner.score(z, expected, PHOTOS.values()) for k, z in conditions.items()}})
    return cases


def receive(root):
    runner = Runner(root / "text", vision=False)
    words, _ = anchors(root)
    report = {"calibration_words": words, "recipient_layer": runner.depths[EXIT],
              "bridge": load_json(root / "relay_bridge.json"),
              "prompts": {p: PROMPTS[p] for p in ("photo", "photo_label")},
              "by_prompt": {p: receive_for_prompt(root, runner, p) for p in ("photo", "photo_label")},
              "mlx_peak_bytes": mx.get_peak_memory()}
    save(Path("outputs/results_jspace_relay.json"), report)


def summarize_sizes(root):
    words, _ = anchors(root)
    variants = {
        "tiny_to_2b": "relay_bridge.json",
        "small_to_2b": "relay_small_bridge.json",
        "tiny_to_4b": "relay_4b_bridge.json",
        "small_to_4b": "relay_4b_small_bridge.json",
    }
    pairs = {key: load_json(root / name) for key, name in variants.items()}
    # The original 2B/Tiny run scored the same no-image prompt but did not store it per row.
    baseline = {row["row"]: row["no_image"] for row in load_json(root / "2b_pilot.json")["photo"]}
    for row in pairs["tiny_to_2b"]["rows"]:
        row.setdefault("no_image", baseline[row["row"]])
    for pair in pairs.values():
        assert [row["row"] for row in pair["rows"]] == list(baseline)
    report = {"prompt": PROMPTS["photo"], "calibration_words": words, "pairs": pairs,
              "donor_parameters_millions": {"tiny": 5.7, "small": 22}}
    save(Path("outputs/results_jspace_vision_to_vl_scale.json"), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT)
    parser.add_argument("--stage",
                        choices=("bridge", "bridge_4b", "bridge_small", "bridge_4b_small", "receive", "summarize_sizes"),
                        required=True)
    args = parser.parse_args()
    mx.set_cache_limit((16 if "4b" in args.stage else 128) * 1024**2)
    mx.set_memory_limit(4 * 1024**3)
    if args.stage == "receive":
        receive(args.checkpoint_dir)
    elif args.stage == "summarize_sizes":
        summarize_sizes(args.checkpoint_dir)
    else:
        bridge(args.checkpoint_dir, "4b" if "4b" in args.stage else "2b",
               "small" if "small" in args.stage else "tiny")
