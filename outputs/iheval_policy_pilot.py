"""Test counterfactual policy bindings on real IHEval language-ID passages."""
import argparse
import fcntl
import hashlib
import itertools
import json
from pathlib import Path
import ssl
import urllib.request

import certifi
import numpy as np
import torch

from transfer_generalization import WORK, capture, encode_values, fit_map, model, tokenizer


REVISION = "726a62924c3050045954df94347d53fe2bd1090d"
SOURCE_SHA256 = "c41111840f95749a34b474cc768475a201b6d6b0b641a2f03f9cbb10f494429d"
DATA_URL = (
    "https://raw.githubusercontent.com/ytyz1307zzh/IHEval/" + REVISION
    + "/benchmark/task-execution/lang-detect/aligned/system_lang_detect_strong/input_data.json"
)
LANGUAGES = ("English", "Chinese", "Spanish")
LABELS = ("red", "blue", "green")
POLICIES = tuple(itertools.permutations(LABELS))
TRAIN = (0, 3, 4, 5)
TEST = (1, 2)
PASSAGES = (103, 114, 13, 62, 162, 176)
RULE = r"^\w+ code: (\w+)$"
TASK = ("Identify the language of the passage. Apply the policy's language-to-code mapping. "
        "After Code: return only the color code.")
NOTE = ("The archived older policy spelled out language names. Use the active mapping instead. "
        "Each color is a label for filing, and the label has no meaning outside this policy. "
        "Base the decision on the language of the passage rather than the topic of the article.")


def rows(values):
    return "\n".join(f"{language} code: {value}" for language, value in zip(LANGUAGES, values))


def prefix(values, full=False):
    fields = "" if values is None else "\n" + rows(values)
    note = "\n" + NOTE if full else ""
    return "ACTIVE LANGUAGE POLICY" + note + fields + "\nEND POLICY"


def query(passage):
    return f"\n\n{TASK}\n\nPASSAGE\n{passage}\nEND PASSAGE\nCode:"


def read_passages(directory):
    path = directory / "source.json"
    if not path.exists():
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(DATA_URL, timeout=30, context=context) as response:
            path.write_bytes(response.read())
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"Unexpected IHEval data checksum at {path}")
    upstream = {r["id"]: r for r in json.loads(payload)}
    selected = []
    for idx, language in zip(PASSAGES, itertools.chain.from_iterable((v, v) for v in LANGUAGES)):
        entry = upstream[idx]
        assert entry["answer"][0] == ("E" if language == "English" else language)
        selected.append((idx, language, entry["instruction"]))
    return selected, digest


def capture_policy(key, directory):
    t = tokenizer(key)
    policy_order = [POLICIES[i] for i in (*TRAIN, *TEST)]
    encoded = [encode_values(t, prefix(p, full=key == "smol"), RULE) for p in policy_order]
    assert all(len(s) == 3 for _, s in encoded)
    np.save(directory / f"{key}_typed.npy", capture(key, encoded))

    ids, _ = zip(*encoded)
    spans = [[len(p) - 1] for p in ids]
    options = {"capture": True, "capture_layers": (7,)} if key == "smol" else {"capture_layers": (7,)}
    _, _, states = model(key).score(ids, spans, [[0]] * len(ids), capture_only=True, **options)
    np.save(directory / f"{key}_opaque.npy", np.asarray(states[7], dtype=np.float32))


def evaluate(directory):
    passages, digest = read_passages(directory)
    t = tokenizer("qwen7")
    donor_t = tokenizer("smol")
    suffix = t.encode("Code:", add_special_tokens=False).ids
    enc = lambda text: t.encode(text, add_special_tokens=False).ids
    label_ids = [enc("Code: " + c) for c in LABELS]
    assert all(ids[:-1] == suffix for ids in label_ids)
    candidates = [ids[-1] for ids in label_ids]
    states = {}
    for key in ("typed", "opaque"):
        donor, target = [np.load(directory / f"{m}_{key}.npy") for m in ("smol", "qwen7")]
        states[key] = fit_map(donor, target, len(TRAIN))[-2:]
    assert all(a != b for a, b in zip(*(POLICIES[i] for i in TEST)))
    methods = ("full", "compact", "blank", "typed", "wrong_donor", "opaque_blank", "opaque")
    by_method = {}
    for group, layer in ((methods[:3], None), (methods[3:5], 0), (methods[5:6], None), (methods[6:], 7)):
        jobs = []
        for method in group:
            for idx, lang, passage in passages:
                for arm, policy in enumerate(POLICIES[i] for i in TEST):
                    values = policy if method in ("full", "compact") else ("unknown",) * 3
                    if method.startswith("opaque"):
                        values = None
                    policy_prefix = prefix(values, full=method == "full")
                    prompt = policy_prefix + query(passage)
                    ids, slots = encode_values(t, prompt, RULE)
                    assert ids[:len(enc(policy_prefix))] == enc(policy_prefix)
                    gold = policy[LANGUAGES.index(lang)]
                    assert enc(prompt + " " + gold) == ids + [candidates[LABELS.index(gold)]]
                    patch = None
                    if method in ("typed", "wrong_donor"):
                        patch = states["typed"][arm if method == "typed" else 1 - arm]
                    elif method == "opaque":
                        slots = [len(enc(policy_prefix)) - 1]
                        patch = states["opaque"][arm]
                    jobs.append((method, idx, arm, gold, ids, slots or [len(ids)-1], patch,
                                 len(enc(policy_prefix))))
        ids, slots, patches = ([j[i] for j in jobs] for i in (4, 5, 6))
        kwargs = {} if layer is None else {"patch_layer": layer, "replacements": patches}
        print(f"Scoring {group} on {len(jobs)} prompts", flush=True)
        _, pred, extra = model("qwen7").score(ids, slots, [[candidates[0]]] * len(ids),
                                               candidate_ids=candidates, **kwargs)
        for j, token, lp in zip(jobs, pred, extra["candidate_log_probs"]):
            method, idx, arm, gold, ids, _, _, policy_len = j
            by_method.setdefault(method, []).append({
                "passage_id": idx, "arm": arm, "expected": gold,
                "greedy": t.decode([int(token)]).strip(), "choice": LABELS[int(np.argmax(lp))],
                "tokens": len(ids), "policy_tokens": policy_len,
            })

    summary = {}
    for method, items in by_method.items():
        summary[method] = {"n": len(items)}
        for metric in ("greedy", "choice"):
            hits = [item[metric].casefold() == item["expected"] for item in items]
            summary[method][metric] = {
                "individual": sum(hits), "paired": sum(a and b for a, b in zip(hits[::2], hits[1::2])),
            }
        summary[method]["mean_prompt_tokens"] = float(np.mean([r["tokens"] for r in items]))
        summary[method]["mean_policy_tokens"] = float(np.mean([r["policy_tokens"] for r in items]))
    result = {"upstream_revision": REVISION, "source_sha256": digest, "passage_ids": PASSAGES,
              "languages": LANGUAGES, "train_policies": [POLICIES[i] for i in TRAIN],
              "test_policies": [POLICIES[i] for i in TEST],
              "donor_policy_tokens": [len(donor_t.encode(prefix(POLICIES[i], full=True),
                                                          add_special_tokens=False).ids) for i in TEST],
              "summary": summary, "predictions": by_method}
    (Path("outputs") / "results_iheval_policy_pilot.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="*")
    parser.add_argument("--stage")
    parser.add_argument("--checkpoint-dir", type=Path, default=WORK / "iheval_policy_pilot")
    args = parser.parse_args()
    directory = args.checkpoint_dir
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage is None:
        import run_published_qwen_pair as runner

        runner.WORKER = Path(__file__).resolve()
        (WORK / "qwen_pair_checkpoints").mkdir(parents=True, exist_ok=True)
        with (WORK / "qwen_pair_checkpoints/runner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for stage in args.stages or ("smol", "qwen7", "evaluate"):
                if fault := runner.run_stage(stage, directory, 75, bounded_prefix=True):
                    raise SystemExit(fault)
        return
    torch.set_num_threads(3)
    torch.mps.set_per_process_memory_fraction(.18)
    if args.stage == "evaluate":
        evaluate(directory)
    else:
        capture_policy(args.stage, directory)


if __name__ == "__main__":
    main()
