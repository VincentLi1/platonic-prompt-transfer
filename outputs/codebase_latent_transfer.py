"""Question-independent activation handoff for controlled multi-file code QA."""
import argparse
import json
from pathlib import Path
import random
import re

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from transformers import AutoTokenizer

from jspace_qwen_vl import fit_map

ROOT = Path("work/codebase_transfer")
COLORS = ("red", "blue", "green", "orange", "purple", "yellow")
MARKER = "# End of repository snapshot."
DEMO = ("Read the Python files and answer with one color word. Follow the code exactly. "
        "A dictionary can select a function defined in another file.")
REVISIONS = {"0.5B": "6b16732e5af5cd9bd600186ad59fa618867ef7a4",
             "1.5B": "b3252a2f97102b1fb1571fec2c9b27219a8536be"}
QWEN35_REVISIONS = {"0.8B": "da28692b5f139cb0ec58a356b437486b7dac7462",
                    "2B": "674aaa7240b91e8012fcad5d791b7dfe5ba90207"}


def dataset():
    rng = random.Random(74189)
    prefixes = (("maple", "pine", "birch", "willow", "hazel", "spruce"),
                ("pulse", "shift", "fold", "tilt", "glide", "trace"))
    keys = (("offline", "cloud", "preview", "batch", "mirror", "debug"),
            ("daily", "rapid", "relay", "manual", "live", "archive"))
    for pair in range(7):
        train = pair < 3
        k = int(not train)
        names = prefixes[k]
        modes = keys[k]
        colors = tuple(rng.sample(COLORS, len(COLORS)))
        order = tuple(rng.sample(range(len(names)), len(names)))
        direct, join = rng.randrange(len(names)), rng.randrange(len(modes))
        for arm in (0, 1):
            values = colors[arm:] + colors[:arm]
            routes = tuple((v + arm) % len(names) for v in order)
            yield {"pair": pair, "arm": arm, "train": train, "names": names, "modes": modes,
                   "values": values, "routes": routes,
                   "questions": [
                      {"kind": "direct", "text": f'What color does {names[direct]}() return?',
                       "answer": values[direct], "file": direct},
                      {"kind": "join", "text": f'What color does run("{modes[join]}") return?',
                       "answer": values[routes[join]], "file": routes[join], "mode": join},
                   ]}


def build_code(row, *, long=False, blank=False, excerpt=None):
    names, modes = row["names"], row["modes"]
    functions = [f'# src/palette/{i}.py\ndef {name}():\n    return "{val if not blank else "unknown"}"\n'
                 for i, (name, val) in enumerate(zip(names, row["values"]))]
    route_lines = [f'    "{mode}": {names[target] if not blank else "unknown"},'
                   for mode, target in zip(modes, row["routes"])]
    main = "# src/runtime.py\nHANDLERS = {\n" + "\n".join(route_lines) + "\n}\n\ndef run(mode):\n    return HANDLERS[mode]()\n"
    if excerpt:
        if excerpt["kind"] == "direct":
            return functions[excerpt["file"]]
        return functions[excerpt["file"]] + "\n# src/runtime.py\nHANDLERS = {\n" + route_lines[excerpt["mode"]] + (
            "\n}\n\ndef run(mode):\n    return HANDLERS[mode]()\n")
    noise = []
    if long:
        for j in range(6):
            # Ordinary unrelated Python files, independent of both repo versions.
            noise.append(f"# src/utils/metrics_{j}.py\n" + "\n".join(
                f"def metric_{j}_{i}(values, limit={i+2}):\n"
                "    result = []\n    for item in values:\n"
                "        if item >= limit:\n            result.append(item * limit)\n"
                "    return result\n" for i in range(12)))
    sections = functions if not noise else [s for pair in zip(functions, noise) for s in pair]
    return "\n".join([*sections, main])


class Worker:
    def __init__(self, root, name, *, lazy=False):
        self.lm, _ = load(str(root / name), lazy=lazy)
        self.t = AutoTokenizer.from_pretrained(root / name)
        self.dec = self.lm.model
        self.hybrid = self.lm.model_type == "qwen3_5"
        self.lfm = self.lm.model_type == "lfm2"
        self.depth = {"slots": 1, "summary": round(len(self.dec.layers) * 0.75)}
        language_model = self.lm.language_model if self.hybrid else self.lm
        self.head = (self.dec.embed_tokens.as_linear if self.lfm or language_model.args.tie_word_embeddings
                     else language_model.lm_head)
        self.norm = self.dec.embedding_norm if self.lfm else self.dec.norm
        if self.hybrid or self.lfm:
            ids, _ = self.encode("", "What color does pulse() return?")
            native_hidden = self.dec(mx.array([ids]))[:, -1:, :]
            native = np.asarray(self.head(native_hidden)[0, -1].astype(mx.float32))
            np.testing.assert_allclose(self.forward(ids), native, rtol=1e-5, atol=1e-5)

    def encode(self, code, question="", *, carrier=None, instruction=DEMO):
        source = f"{instruction}\n\n{code}\n{MARKER}"
        if question:
            source += f"\n\nQuestion: {question}"
        text = self.t.apply_chat_template([{"role": "user", "content": source}],
                                          tokenize=False, add_generation_prompt=bool(question),
                                          **({"enable_thinking": False} if self.hybrid else {}))
        if self.lfm and question and text.endswith("<think>"):
            # Match the answer-only evaluation used for Qwen3.5.
            text += "</think>\n\n"
        encoded = self.t(text, add_special_tokens=False, return_offsets_mapping=True)
        positions = []
        if carrier == "slots":
            for match in re.finditer(r'(?m)^    return "([a-z]+)"$|^    "[a-z]+": ([a-z]+),$', text):
                lo, hi = match.span(1 if match[1] else 2)
                positions.append(max(i for i, (a,b) in enumerate(encoded.offset_mapping) if a < hi and b > lo))
            assert len(positions) == 12
        if carrier == "summary":
            lo = text.index(MARKER)
            hi = lo + len(MARKER)
            positions = [i for i,(a,b) in enumerate(encoded.offset_mapping) if a < hi and b > lo][-4:]
            assert len(positions) == 4
        return encoded.input_ids, positions

    def forward(self, ids, *, carrier=None, positions=(), patch=None, capture=False):
        h = self.dec.embed_tokens(mx.array([ids]))
        mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None) if self.hybrid or self.lfm else None
        for i, block in enumerate(self.dec.layers, 1):
            stateful = (self.hybrid and block.is_linear) or (self.lfm and not block.is_attention_layer)
            block_mask = ssm_mask if stateful else mask
            h = block(h, block_mask, None)
            if carrier and i == self.depth[carrier]:
                index = mx.array(positions)
                if capture:
                    return np.array(h[0, index].astype(mx.float32))
                h[0, index] = mx.array(patch, dtype=h.dtype)
        return np.asarray(self.head(self.norm(h[:, -1:, :]))[0, -1].astype(mx.float32))

    def capture(self, row, length, carrier):
        ids, positions = self.encode(build_code(row, long=length == "long"), carrier=carrier)
        return self.forward(ids, carrier=carrier, positions=positions, capture=True)

    def score(self, code, question, *, carrier=None, patch=None):
        ids, positions = self.encode(code, question, carrier=carrier)
        logits = self.forward(ids, carrier=carrier, positions=positions, patch=patch)
        pieces = [int(logits.argmax())]
        best = self.t.decode(pieces).strip().casefold()
        if self.lfm:
            for _ in range(3):
                if best in COLORS or (best and all(not color.startswith(best) for color in COLORS)):
                    break
                continuation = self.forward(ids + pieces, carrier=carrier, positions=positions, patch=patch)
                pieces.append(int(continuation.argmax()))
                best = self.t.decode(pieces).strip().casefold()
        scores = {}
        for color in COLORS:
            forms = [self.t.encode(s, add_special_tokens=False)
                     for s in (color, " " + color, color.capitalize())]
            ids_for_color = [v[0] for v in forms if len(v) == 1] or [forms[0][0]]
            scores[color] = float(logits[ids_for_color].max())
        return {"greedy": best, "choice": max(scores, key=scores.get), "tokens": len(ids)}


def source(root, revisions):
    worker = Worker(root, next(iter(revisions)))
    rows = list(dataset())
    capture = {}
    for length in ("short", "long"):
        for carrier in ("slots", "summary"):
            capture[f"{length}_{carrier}"] = np.stack([worker.capture(row, length, carrier) for row in rows])
        print(f"Donor captured {length} repositories before seeing any questions", flush=True)
    np.savez(root / "donor_keys.npz", **capture)


def target(root, revisions):
    worker = Worker(root, next(reversed(revisions)))
    rows = list(dataset())
    n = sum(row["train"] for row in rows)
    donor = np.load(root / "donor_keys.npz")
    output = []
    for length in ("short", "long"):
        mapped, control, native = {}, {}, {}
        for carrier in ("slots", "summary"):
            native[carrier] = np.stack([worker.capture(row, length, carrier) for row in rows])
            states = donor[f"{length}_{carrier}"]
            a = states[:n].reshape(-1, states.shape[-1])
            b = native[carrier][:n].reshape(-1, native[carrier].shape[-1])
            for result, shuffle in ((mapped, False), (control, True)):
                matrix = fit_map(a - a.mean(0), b - b.mean(0), shuff=shuffle)
                result[carrier] = (states - a.mean(0)) @ matrix + b.mean(0)
        for i, row in enumerate(rows[n:], n):
            for q in row["questions"]:
                variants = {"question_only": worker.score("", q["text"]),
                            "empty_slots": worker.score(build_code(row, blank=True), q["text"]),
                            "full_code": worker.score(build_code(row, long=length == "long"), q["text"]),
                            "retrieved_source": worker.score(build_code(row, excerpt=q), q["text"])}
                for carrier in ("slots", "summary"):
                    scaffold = build_code(row, blank=True) if carrier == "slots" else ""
                    patches = {"mapped": mapped[carrier][i], "self": native[carrier][i],
                               "opposite": mapped[carrier][i ^ 1], "shuffled": control[carrier][i]}
                    for label, patch in patches.items():
                        variants[f"{carrier}_{label}"] = worker.score(scaffold, q["text"],
                                                                     carrier=carrier, patch=patch)
                output.append({"pair": row["pair"], "arm": row["arm"], "context": length,
                               "query": q, "variants": variants})
        print(f"Evaluated {length} repositories", flush=True)
    report = {"cases": output, "dataset": rows, "models": revisions, "layers_one_based": worker.depth,
              "example_repository": build_code(rows[n]), "worker_mlx_peak_bytes": mx.get_peak_memory()}
    filename = "results_codebase_latent_transfer_qwen35.json" if worker.hybrid else "results_codebase_latent_transfer.json"
    (Path("outputs") / filename).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("source", "target"), required=True)
    parser.add_argument("--family", choices=("qwen25", "qwen35"), default="qwen25")
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    revisions = QWEN35_REVISIONS if args.family == "qwen35" else REVISIONS
    (source if args.stage == "source" else target)(args.checkpoint_dir, revisions)
