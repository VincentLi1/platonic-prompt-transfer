"""Run the Plato's Key swap protocol on public CounterFact triples.

Tested with Python 3.11, torch 2.15.0, transformers 4.57.6,
NumPy 2.4.6, and SciPy 1.17.1.
The input is https://rome.baulab.info/data/dsets/counterfact.json
(SHA-256 d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f).
The two pinned checkpoints are downloaded if local model directories are absent.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import heapq
import json
from pathlib import Path
import unicodedata

import numpy as np
from scipy.linalg import svd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "qwen": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "smol": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
}
TEMPLATES = {
    "P36": "The capital of {} is",
    "P17": "{} is located in the country of",
    "P30": "{} is located on the continent of",
    "P27": "{} is a citizen of",
    "P37": "An official language of {} is",
    "P103": "The native language of {} is",
    "P106": "{} worked as a",
    "P19": "{} was born in",
    "P20": "{} died in",
    "P159": "The headquarters of {} are in",
    "P176": "{} was manufactured by",
    "P178": "{} was developed by",
    "P449": "{} originally aired on",
    "P495": "{} originated in",
    "P641": "The sport played by {} is",
    "P1303": "The instrument played by {} is the",
}
LAYER_FRACTIONS = (0.2, 0.3, 0.4, 0.5)


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold().strip()


@dataclass(frozen=True)
class Fact:
    case_id: int
    relation: str
    subject: str
    answer: str

    @property
    def prompt(self):
        return TEMPLATES[self.relation].format(self.subject)


def sample_facts(path, cap, seed):
    rows = defaultdict(list)
    for item in json.loads(path.read_text()):
        fact = item["requested_rewrite"]
        relation = fact["relation_id"]
        if relation in TEMPLATES:
            rows[relation].append(Fact(
                item["case_id"], relation, fact["subject"].strip(),
                fact["target_true"]["str"].strip(),
            ))

    facts = []
    for relation in sorted(rows):
        grouped = defaultdict(list)
        for fact in rows[relation]:
            grouped[normalize(fact.subject)].append(fact)
        unique = [
            items[0] for items in grouped.values()
            if len({normalize(f.answer) for f in items}) == 1
        ]
        rng = np.random.default_rng(seed + int(relation[1:]))
        facts.extend(unique[i] for i in rng.permutation(len(unique))[:cap])
    return facts


def subject_split(subject, seed):
    # Hash the normalized subject alone so it cannot leak across relations.
    key = f"{seed}:{normalize(subject)}".encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 100
    return "train" if bucket < 65 else "validation" if bucket < 80 else "test"


def token_batch(prompts, answers):
    sequences = [prompt + answer[:-1] for prompt, answer in zip(prompts, answers)]
    width = max(map(len, sequences))
    ids = [seq + [0] * (width - len(seq)) for seq in sequences]
    positions = [(i, len(prompt) - 1 + j)
                 for i, (prompt, answer) in enumerate(zip(prompts, answers))
                 for j in range(len(answer))]
    rows, columns = zip(*positions)
    return ids, list(rows), list(columns)


def collect_greedy(greedy, answers, outcomes, first_tokens):
    offset = 0
    for answer in answers:
        first_tokens.append(greedy[offset])
        outcomes.append(greedy[offset:offset + len(answer)] == answer)
        offset += len(answer)


class CaptureComplete(Exception):
    pass


class Model:
    prefix_ids = ()
    length_bucket_screening = False

    def __init__(self, key, directory, device, batch_size):
        self.key = key
        checkpoint, revision = MODELS[key]
        local_dir = directory / key
        source = str(local_dir) if local_dir.is_dir() else checkpoint
        kwargs = {} if local_dir.is_dir() else {"revision": revision}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(
            source, dtype=torch.float16 if device == "mps" else torch.float32,
            **kwargs,
        ).eval().to(device)
        self.device = device
        self.batch_size = batch_size
        self.dtype = self.model.dtype
        self.blocks = self.model.model.layers
        self.layers = tuple(round(len(self.blocks) * f) - 1 for f in LAYER_FRACTIONS)

    def hidden_states(self, ids):
        return self.model.model(input_ids=ids, use_cache=False).last_hidden_state

    def logits(self, hidden):
        return self.model.lm_head(hidden)

    def encode(self, fact):
        prefix, _ = TEMPLATES[fact.relation].split("{}")
        end = len(prefix) + len(fact.subject)
        encoded = self.tokenizer(
            fact.prompt, add_special_tokens=False, return_offsets_mapping=True,
        )
        position = max(i for i, (a, b) in enumerate(encoded.offset_mapping) if a < end and b > len(prefix))
        return [*self.prefix_ids, *encoded.input_ids], position + len(self.prefix_ids)

    def answer_tokens(self, prompt, answer, prompt_ids):
        encoded = self.tokenizer(prompt + " " + answer, add_special_tokens=False)
        full_ids = [*self.prefix_ids, *encoded.input_ids]
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError(f"Answer tokenization changes prompt boundary for {prompt!r}")
        return full_ids[len(prompt_ids):]

    @torch.inference_mode()
    def score(self, prompts, subjects, answers, *, capture=False, patch_layer=None, replacements=None,
              capture_layers=None, capture_only=False, candidate_ids=None):
        """Test whether unrestricted greedy decoding starts with all target tokens.

        Teacher-forcing each target prefix is equivalent to greedy generation up
        to the first mismatch, and lets us score all token positions in one pass.
        """
        outcomes, first_tokens, candidate_scores = [], [], []
        captured = {layer: [] for layer in (self.layers if capture_layers is None else capture_layers)}
        span_mode = isinstance(subjects[0], (list, tuple))
        for start in range(0, len(prompts), self.batch_size):
            end = min(start + self.batch_size, len(prompts))
            batch_prompts, batch_answers = prompts[start:end], answers[start:end]
            ids, rows, columns = token_batch(batch_prompts, batch_answers)
            # With causal attention, right padding cannot influence scored logits.
            ids = torch.tensor(ids, device=self.device)
            row = torch.arange(len(batch_prompts), device=self.device)
            batch_subjects = subjects[start:end]
            if span_mode:
                lengths = [len(span) for span in batch_subjects]
                rows_span = [i for i, length in enumerate(lengths) for _ in range(length)]
                cols_span = [pos for span in batch_subjects for pos in span]
            else:
                subject = torch.tensor(batch_subjects, device=self.device)
            hooks = []

            def capture_state(layer):
                def hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    if span_mode:
                        keys = hidden[rows_span, cols_span].float().cpu().numpy()
                        captured[layer].extend(np.split(keys, np.cumsum(lengths[:-1])))
                    else:
                        captured[layer].append(hidden[row, subject].float().cpu().numpy())
                    if capture_only and layer == max(captured):
                        raise CaptureComplete
                return hook

            if capture:
                for layer in captured:
                    hooks.append(self.blocks[layer].register_forward_hook(capture_state(layer)))
            if patch_layer is not None:
                values = np.concatenate(replacements[start:end]) if span_mode else replacements[start:end]
                patch = torch.as_tensor(values, device=self.device, dtype=self.dtype)

                def swap_state(_module, _inputs, output):
                    is_tuple = isinstance(output, tuple)
                    hidden = output[0] if is_tuple else output
                    changed = hidden.clone()
                    if span_mode:
                        changed[rows_span, cols_span] = patch
                    else:
                        changed[row, subject] = patch
                    return (changed, *output[1:]) if is_tuple else changed

                hooks.append(self.blocks[patch_layer].register_forward_hook(swap_state))
            try:
                hidden = self.hidden_states(ids)
            except CaptureComplete:
                continue
            finally:
                for hook in hooks:
                    hook.remove()

            logits = self.logits(hidden[rows, columns])
            greedy = logits.argmax(dim=-1).tolist()
            if candidate_ids is not None:
                if any(len(answer) != 1 for answer in batch_answers):
                    raise ValueError("Candidate scoring expects one-token answers")
                candidate_scores.append(logits.float().log_softmax(dim=-1)[:, candidate_ids].cpu().numpy())
            collect_greedy(greedy, batch_answers, outcomes, first_tokens)
        states = (captured if span_mode else {k: np.concatenate(v) for k, v in captured.items()}) if capture else {}
        if candidate_scores:
            states["candidate_log_probs"] = np.concatenate(candidate_scores)
        return np.array(outcomes), np.array(first_tokens), states

    def screen(self, facts):
        encoded = [self.encode(fact) for fact in facts]
        self.prompts, self.positions = map(list, zip(*encoded))
        self.answers = [self.answer_tokens(fact.prompt, fact.answer, prompt_ids)
                        for fact, prompt_ids in zip(facts, self.prompts)]
        if self.length_bucket_screening:
            order = sorted(range(len(facts)), key=lambda i: len(self.prompts[i]) + len(self.answers[i]))
            recalled, _, states = self.score(
                [self.prompts[i] for i in order], [self.positions[i] for i in order],
                [self.answers[i] for i in order], capture=True,
            )
            restore = np.argsort(order)
            self.recalled = recalled[restore]
            self.states = {layer: states[layer][restore] for layer in self.layers}
        else:
            self.recalled, _, self.states = self.score(
                self.prompts, self.positions, self.answers, capture=True,
            )
        print(f"{self.key}: {self.recalled.sum()}/{len(facts)} recalled; candidate blocks {self.layers}",
              flush=True)

    def evaluate(self, pairs, layer=None, replacement=None):
        sources, destinations = zip(*pairs)
        return self.score(
            [self.prompts[i] for i in destinations], [self.positions[i] for i in destinations],
            [self.answers[i] for i in sources], patch_layer=layer, replacements=replacement,
        )[:2]

    def restrict_screen(self, indices):
        self.prompts = [self.prompts[i] for i in indices]
        self.positions = [self.positions[i] for i in indices]
        self.answers = [self.answers[i] for i in indices]
        self.recalled = self.recalled[indices]
        self.states = {layer: states[indices] for layer, states in self.states.items()}


def make_swaps(facts, eligible, models, seed):
    """One same-relation pair per subject, evaluated in both swap directions."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for idx in rng.permutation(eligible).tolist():
        fact = facts[idx]
        subject = normalize(fact.subject)
        if subject in seen:
            continue
        seen.add(subject)
        groups[fact.relation][normalize(fact.answer)].append(idx)

    pairs = []
    for relation in sorted(groups):
        by_answer = groups[relation]
        heap = [(-len(items), key) for key, items in by_answer.items()]
        heapq.heapify(heap)
        while len(heap) > 1:
            _, a = heapq.heappop(heap)
            left = by_answer[a].pop()
            skipped = []
            while heap:
                size, b = heapq.heappop(heap)
                # Defining success with a distinct first token prevents a
                # recipient answer from also counting as a donor answer.
                match = next((i for i, right in enumerate(by_answer[b])
                              if all(m.answers[left][0] != m.answers[right][0] for m in models)), None)
                if match is not None:
                    right = by_answer[b].pop(match)
                    pairs.extend(((left, right), (right, left)))
                    if by_answer[b]:
                        heapq.heappush(heap, (-len(by_answer[b]), b))
                    break
                skipped.append((size, b))
            for item in skipped:
                heapq.heappush(heap, item)
            if by_answer[a]:
                heapq.heappush(heap, (-len(by_answer[a]), a))
    return pairs


def alignment(source, target, *, permutation=None, random_seed=None):
    a, b = source.mean(axis=0), target.mean(axis=0)
    x, y = source - a, target - b
    scale = np.linalg.norm(y) / np.linalg.norm(x)
    if random_seed is None:
        cross = x.T @ (y if permutation is None else y[permutation])
        u, _, vt = svd(cross, full_matrices=False)
        rotation = u @ vt
    else:
        rng = np.random.default_rng(random_seed)
        shape = (max(len(a), len(b)), min(len(a), len(b)))
        q, r = np.linalg.qr(rng.standard_normal(shape))
        q *= np.sign(np.diag(r))
        rotation = q if len(a) >= len(b) else q.T

    def transform(values):
        return b + scale * ((values - a) @ rotation)

    return transform


def paired_delta(aligned, control, seed):
    # The two directions of each reciprocal fact pair share subjects.
    delta = (aligned.astype(float) - control).reshape(-1, 2).mean(axis=1)
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, (10000, len(delta)), replace=True).mean(axis=1)
    null = (rng.choice([-1, 1], (10000, len(delta))) * delta).mean(axis=1)
    return {
        "delta": float(delta.mean()), "bootstrap_ci_95": np.quantile(boot, (0.025, 0.975)).tolist(),
        "two_sided_p": float((1 + (np.abs(null) >= abs(delta.mean()) - 1e-12).sum()) / 10001),
    }


def select_blocks(donor, recipient, fit, validation, mapped_validation=None):
    print(f"Selecting blocks for {donor.key} -> {recipient.key}", flush=True)
    val_source = [source for source, _ in validation]
    selection = []
    for source_layer in donor.layers:
        for target_layer in recipient.layers:
            if mapped_validation is None:
                source = donor.states[source_layer][fit].astype(np.float64)
                target = recipient.states[target_layer][fit].astype(np.float64)
                mapped = alignment(source, target)(donor.states[source_layer][val_source])
            else:
                mapped = mapped_validation[f"{source_layer}_{target_layer}"]
            success, _ = recipient.evaluate(validation, target_layer, mapped)
            selection.append((int(success.sum()), source_layer, target_layer))
    wins, source_layer, target_layer = max(selection, key=lambda item: item[0])
    print(f"  Chosen blocks (zero-indexed): {source_layer} -> {target_layer}, "
          f"{wins}/{len(validation)} validation transfers", flush=True)
    return selection


def test_alignments(donor, recipient, fit, test, source_layer, target_layer, seed):
    sources = [source for source, _ in test]
    source = donor.states[source_layer][fit].astype(np.float64)
    target = recipient.states[target_layer][fit].astype(np.float64)
    test_keys = donor.states[source_layer][sources]
    mapper = alignment(source, target)
    matched = mapper(test_keys)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(fit))
    shuffled = alignment(source, target, permutation=perm)(test_keys)
    random = alignment(source, target, random_seed=seed)(test_keys)
    return mapper, {"aligned": matched, "shuffled_alignment": shuffled, "random_rotation": random}


def score_direction(donor, recipient, validation, test, facts, seed, selection, aligned,
                    mapper=None, example=None, diagnostics=False):
    _, source_layer, target_layer = max(selection, key=lambda item: item[0])
    sources, destinations = map(list, zip(*test))
    val_source = [source for source, _ in validation]
    interventions = {
        "unpatched": (None, None),
        "self_swap": (target_layer, recipient.states[target_layer][sources]),
        **{name: (target_layer, replacement) for name, replacement in aligned.items()},
    }
    outcomes = {}
    first_tokens = {}
    first_token_matches = {}
    for name, (block, replacement) in interventions.items():
        outcomes[name], ids = recipient.evaluate(test, block, replacement)
        first_tokens[name] = recipient.tokenizer.batch_decode(ids[:, None].tolist())
        first_token_matches[name] = int((ids == [recipient.answers[i][0] for i in sources]).sum())

    # Patching a subject with its own state must preserve recall.
    identity_pairs = list(zip(destinations, destinations))
    identity, _ = recipient.evaluate(identity_pairs, target_layer, recipient.states[target_layer][destinations])
    assert identity.all(), f"Identity patch preserved only {int(identity.sum())}/{len(identity)} answers"
    assert not outcomes["unpatched"].any(), "An unpatched prompt unexpectedly produced the donor answer"

    summary = {name: {"correct": int(values.sum()), "total": len(values), "accuracy": float(values.mean())}
               for name, values in outcomes.items()}
    print(f"  Test: {summary}", flush=True)
    records = [
        {"donor_case_id": facts[src].case_id, "recipient_case_id": facts[dst].case_id,
         "relation": facts[src].relation,
         "donor_prompt": facts[src].prompt, "donor_answer": facts[src].answer,
         "recipient_prompt": facts[dst].prompt, "recipient_answer": facts[dst].answer,
         "success": {name: bool(values[i]) for name, values in outcomes.items()},
         "first_generated_token": {name: values[i] for name, values in first_tokens.items()}}
        for i, (src, dst) in enumerate(test)
    ]
    result = {
        "donor": donor.key, "recipient": recipient.key,
        "donor_block_zero_indexed": source_layer, "recipient_block_zero_indexed": target_layer,
        "validation_grid": [
            {"correct": c, "donor_block": a, "recipient_block": b} for c, a, b in selection
        ],
        "validation_swaps": len(validation), "test": summary,
        "aligned_vs_shuffled": paired_delta(outcomes["aligned"], outcomes["shuffled_alignment"], seed),
        "aligned_vs_random": paired_delta(outcomes["aligned"], outcomes["random_rotation"], seed),
        "identity_sanity_check_correct": int(identity.sum()), "test_records": records,
    }
    if example is not None:
        result["greedy_examples"] = example(
            donor, recipient, source_layer, target_layer, mapper, facts, test, outcomes["aligned"],
        )
    if diagnostics:
        self_validation = {}
        for layer in recipient.layers:
            success, _ = recipient.evaluate(validation, layer, recipient.states[layer][val_source])
            self_validation[layer] = int(success.sum())
        self_layer = max(self_validation, key=self_validation.get)
        self_test, _ = recipient.evaluate(test, self_layer, recipient.states[self_layer][sources])
        result["diagnostics"] = {
            "first_token_matches": first_token_matches,
            "self_swap_validation_by_layer": self_validation,
            "self_swap_selected_block_zero_indexed": self_layer,
            "self_swap_separately_tuned_correct": int(self_test.sum()),
            "self_swap_separately_tuned_total": len(self_test),
        }
        print(f"  Diagnostics: {result['diagnostics']}", flush=True)
    return result


def run_direction(donor, recipient, fit, validation, test, facts, seed, example=None, diagnostics=False):
    selection = select_blocks(donor, recipient, fit, validation)
    _, source_layer, target_layer = max(selection, key=lambda item: item[0])
    mapper, aligned = test_alignments(donor, recipient, fit, test, source_layer, target_layer, seed)
    return score_direction(donor, recipient, validation, test, facts, seed, selection, aligned,
                           mapper, example, diagnostics)


def main(*, model_specs=MODELS, model_class=Model, default_output="outputs/results.json",
         example=None, reserved_subjects=(), diagnostics=False, bidirectional=True,
         screen_donor_on_recipient_recall=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("work/counterfact.json"))
    parser.add_argument("--model-dir", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path(default_output))
    parser.add_argument("--device", choices=("cpu", "mps"),
                        default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cap-per-relation", type=int, default=450)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()
    torch.set_num_threads(4)
    facts = sample_facts(args.data, args.cap_per_relation, args.seed)
    sample_counts = dict(Counter(f.relation for f in facts))
    sampled_facts = len(facts)
    print(f"Screening {len(facts)} CounterFact facts on {args.device}", flush=True)

    def screen(key, pool):
        model = model_class(key, args.model_dir, args.device, args.batch_size)
        model.screen(pool)
        return model

    if screen_donor_on_recipient_recall:
        donor_key, recipient_key = model_specs
        recipient = screen(recipient_key, facts)
        indices = np.flatnonzero(recipient.recalled).tolist()
        recipient.restrict_screen(indices)
        facts = [facts[i] for i in indices]
        donor = screen(donor_key, facts)
        models = [donor, recipient]
    else:
        models = [screen(key, facts) for key in model_specs]
    splits = defaultdict(list)
    for idx in np.flatnonzero(models[0].recalled & models[1].recalled).tolist():
        if normalize(facts[idx].subject) in reserved_subjects:
            continue
        splits[subject_split(facts[idx].subject, args.seed)].append(idx)
    validation = make_swaps(facts, splits["validation"], models, args.seed + 1)
    test = make_swaps(facts, splits["test"], models, args.seed + 2)
    print(f"Jointly recalled facts: {[(k, len(v)) for k, v in sorted(splits.items())]}; "
          f"{len(validation)} validation and {len(test)} test swaps", flush=True)
    if len(splits["train"]) < 2 or not validation or not test:
        raise RuntimeError("Insufficient shared recall to fit and evaluate")

    directions = (models, models[::-1]) if bidirectional else (models,)
    report = {
        "models": model_specs, "device": args.device, "seed": args.seed,
        "torch": torch.__version__, "sampled_facts": sampled_facts,
        "cap_per_relation": args.cap_per_relation,
        "sample_counts_by_relation": sample_counts,
        "recalled_by_model": {m.key: int(m.recalled.sum()) for m in models},
        "screened_by_model": {
            m.key: len(facts) if screen_donor_on_recipient_recall and m is models[0] else sampled_facts
            for m in models
        },
        "joint_recall_by_split": {k: len(v) for k, v in splits.items()},
        "joint_recall_by_relation_and_split": {
            k: dict(Counter(facts[i].relation for i in v)) for k, v in splits.items()
        },
        "fit_case_ids": [facts[i].case_id for i in splits["train"]],
        "validation_case_pairs": [[facts[a].case_id, facts[b].case_id] for a, b in validation],
        "directions": [
            run_direction(donor, recipient, splits["train"], validation, test, facts,
                          args.seed + 3, example, diagnostics)
            for donor, recipient in directions
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
