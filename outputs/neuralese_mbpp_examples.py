"""Measure 1, 3, and 5 donor demonstrations on held-out MBPP assertions."""
import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from neuralese_kv_pilot import (
    Frozen, datasets, mapped, pack_all, receiver_cache, ridge_fit, upstream_helpers,
)
from neuralese_mbpp_scale import score

RESULTS = Path("outputs/results_neuralese_mbpp_examples.json")
SCALE = Path("outputs/results_neuralese_mbpp_scale.json")
COUNTS = (1, 3, 5)


def demonstrations():
    # New examples, generated independently of the official MBPP assertions.
    text = ("some red sand", "navy silk", "new clock tower", "slow blue fin", "wild ripe kiwi")
    shared_strings = (("bottle", "be"), ("apricot", "tp"), ("cinnamon", "ni"),
                      ("jumping", "gmu"), ("whistle", "wsl"))
    collections = (
        ((7, 1, 7), 7), ((4, 3, 9), 8), ((0, 1, 1, 1), 1), ((2, 5, 3), 4), ((4, 5, 4, 6), 4),
    )
    fixtures = {
        118: ([(s,) for s in text], lambda s: s.split(" ")),
        451: ([(f" {s.replace(' ', '   ')}  ",) for s in text], lambda s: s.replace(" ", "")),
        18: (shared_strings, lambda s, remove: "".join(x for x in s if x not in remove)),
        226: ([(s.replace(" ", ""),) for s in text], lambda s: s[::2]),
        427: ([("2019-02-07",), ("2004-11-18",), ("1993-08-23",), ("2011-12-01",), ("1987-06-14",)],
              lambda s: "-".join(s.split("-")[::-1])),
        396: ([("otter",), ("radar",), ("plump",), ("eagle",), ("plaid",)],
              lambda s: "Valid" if s[0] == s[-1] else "Invalid"),
        250: (collections, lambda items, target: items.count(target)),
        105: ([([True, False, True, False],), ([False, False, False],), ([True, True],),
                ([False, True, False],), ([True, True, False, True],)], lambda values: sum(values)),
        132: ([(tuple(s.split()[0]),) for s in text], lambda values: "".join(values)),
        70: ([([(1,), (7,)],), ([(8, 2), (3,)],), ([(4, 6), (9, 2)],),
              ([(2, 3, 5), (8, 3), (4, 6)],), ([(8,), (4,), (6,)],)],
             lambda rows: len({len(row) for row in rows}) == 1),
        95: ([([[2, 8], [5, 6, 7]],), ([[3, 6], [8], [1, 4]],), ([[3], [1], [4]],),
              ([[3, 1, 2, 4], [8, 4, 2, 9]],), ([[8, 4], [8, 2], [2, 4, 6]],)],
             lambda rows: min(map(len, rows))),
        227: ([(3, 4, 5), (-7, 8, 6), (3, -2, 8), (5, 8, -4), (12, 23, 14)], min),
        17: ([(x,) for x in (3, 7, 2, 8, 12)], lambda x: 4 * x),
        139: ([(x,) for x in (3, 7, 2, 8, 12)], lambda x: 2 * 3.1415 * x),
        409: ([([(3, 4), (2, 5)],), ([(2, 3), (1, 4), (2, 7)],), ([(1, 19), (4, 2)],),
               ([(5, 5), (2, 7), (3, 2)],), ([(4, 4), (7, 7), (6, 2)],)],
              lambda rows: min(x*y for x, y in rows)),
        244: ([(x,) for x in (8, 4, 10, 16, 33)], lambda x: (math.isqrt(x) + 1)**2),
    }
    rows = {}
    for task, (arguments, expected) in fixtures.items():
        rows[task] = [{"args": args, "expected": expected(*args)} for args in arguments]
    return rows


def prompt(row, use_count, *, donor=False):
    description, _ = row["spec"].rsplit("\n# Example: ", 1)
    examples = []
    for demo in row["demonstrations"][:use_count]:
        args = ", ".join(map(repr, demo["args"]))
        examples.append(f"# Example: assert f0({args}) == {demo['expected']!r}")
    return ("Code:\n" if donor else "") + "\n".join([description, *examples])


def source(root, rows):
    donor = Frozen("0.5B")
    for count in COUNTS:
        for row in rows:
            # Verify the demonstration always reaches the donor capture.
            assert len(donor.ids(prompt(row, count, donor=True))) <= 256, (row["id"], count)
        np.save(root / f"fewshot_{count}.npy", pack_all(donor, [prompt(row, count, donor=True) for row in rows]))


def target(root, rows, calibration, helpers):
    worker = Frozen("1.5B")
    maps = ridge_fit(np.load(root / "source_fit.npy", mmap_mode="r"), pack_all(worker, calibration))
    arrays = {count: np.load(root / f"fewshot_{count}.npy", mmap_mode="r") for count in COUNTS}
    output = []
    for i, row in enumerate(rows):
        header = worker.ids("\n" + row["header"])
        predictions = {"mapped_0": row["conditions"]["donor_description"]}
        for count in COUNTS:
            text = prompt(row, count)
            prefix = worker.ids(text)
            options = [
                ("text", prefix + header, receiver_cache(worker.model.layers)),
                ("native_64", header, worker.inject(worker.get(text))),
                ("mapped_64", header, worker.inject(mapped(arrays[count][i], maps))),
            ]
            if count == max(COUNTS):
                options.append(("exact_native", header, worker.capture(prefix)))
                options.append(("opposite", header, worker.inject(mapped(arrays[count][(i+1) % len(rows)], maps))))
            for name, input_ids, cache in options:
                decoded, _ = worker.generate(input_ids, cache)
                cleaned = helpers["clean_generated_body"](row["header"], decoded)
                predictions[f"{name}_{count}"] = score(cleaned, row)
        record = {k: row[k] for k in ("id", "spec", "header", "core", "edge", "imports", "demonstrations")}
        output.append({**record, "conditions": predictions})
        print(row["id"], {name: result["pass"] for name, result in predictions.items()}, flush=True)
    summary = {
        name: {key: sum(row["conditions"][name][key] for row in output)
               for key in ("seen", "all_held_out", "pass")}
        for name in output[0]["conditions"]
    }
    RESULTS.write_text(json.dumps({"summary": summary, "cases": output}, indent=2) + "\n")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("source", "target"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    mx.set_cache_limit(48 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    demos = demonstrations()
    saved = {row["id"]: row for row in json.loads(SCALE.read_text())["cases"]}
    rows = [{**saved[task], "demonstrations": examples} for task, examples in demos.items()]
    if args.stage == "source":
        source(args.checkpoint_dir, rows)
    else:
        helpers = upstream_helpers()
        calibration, *_ = datasets(args.checkpoint_dir, helpers)
        target(args.checkpoint_dir, rows, calibration, helpers)


if __name__ == "__main__":
    main()
