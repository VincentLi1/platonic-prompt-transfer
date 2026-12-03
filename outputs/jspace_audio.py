"""Exploratory J-space steering between Pythia and a speech keyword classifier."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random

import numpy as np
import torch

import jspace_replication as core


ROOT = Path("work/jspace/audio")
HELD_OUT = {"eight", "six", "dog", "house", "right", "stop", "visual", "happy"}
AUDIO_CAL, AUDIO_TEST = 6, 10
AUDIO_LAYER = 7


def inputs(root):
    import pyarrow.parquet as pq
    import soundfile as sf
    from transformers import ASTFeatureExtractor

    p = pq.ParquetFile(root / "speech_test.parquet")
    meta = p.read(columns=["label", "speaker_id", "is_unknown"])
    table = json.loads(meta.schema.metadata[b"huggingface"])["info"]["features"]
    labels = table["label"]["names"]
    choices = [i for i, row in enumerate(meta.to_pylist())
               if not row["is_unknown"] and 0 <= row["label"] < len(labels)]
    random.Random(core.SEED).shuffle(choices)
    picked, speakers = {}, set()
    for idx in choices:
        row = meta.slice(idx, 1).to_pylist()[0]
        if row["speaker_id"] in speakers:
            continue
        picked[idx] = labels[row["label"]]
        speakers.add(row["speaker_id"])
        if len(picked) == AUDIO_CAL + AUDIO_TEST:
            break
    assert len(picked) == AUDIO_CAL + AUDIO_TEST
    audio = {}
    offset = 0
    for group in range(p.num_row_groups):
        n = p.metadata.row_group(group).num_rows
        indices = sorted(i for i in picked if offset <= i < offset + n)
        if indices:
            chunk = p.read_row_group(group, columns=["audio"])
            for i in indices:
                data = chunk["audio"][i-offset].as_py()["bytes"]
                waveform, rate = sf.read(BytesIO(data), dtype="float32")
                assert rate == 16000 and waveform.ndim == 1
                audio[i] = waveform
        offset += n
    extractor = ASTFeatureExtractor.from_pretrained(root / "model")
    vectors = extractor(list(audio[i] for i in picked), sampling_rate=16000, return_tensors="pt").input_values
    np.save(root / "inputs.npy", vectors.numpy())
    (root / "clips.json").write_text(json.dumps([{"row": i, "word": picked[i]} for i in picked], indent=2) + "\n")


def language_lenses(root):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root.parent / "pythia")
    config = json.loads((root / "model/config.json").read_text())
    concepts = []
    for k, word in config["id2label"].items():
        ids = tokenizer.encode(" " + word, add_special_tokens=False)
        if len(ids) == 1:
            concepts.append({"id":int(k), "word":word, "token":ids[0]})
    concepts.sort(key=lambda c: (c["word"] in HELD_OUT, c["word"]))
    assert {c["word"] for c in concepts[-len(HELD_OUT):]} == HELD_OUT
    (root / "concepts.json").write_text(json.dumps(concepts, indent=2) + "\n")
    texts = json.loads((root.parent / "texts.json").read_text())
    worker = AutoModelForCausalLM.from_pretrained(root.parent / "pythia", dtype=torch.float32,
                                                 attn_implementation="eager").eval().requires_grad_(False)
    core.compute_lm_lenses(root, worker, concepts, texts)


def audio_lens(root):
    from transformers import ASTForAudioClassification

    worker = ASTForAudioClassification.from_pretrained(root / "model", attn_implementation="eager").eval()
    worker.requires_grad_(False)
    classes = [r["id"] for r in json.loads((root/"concepts.json").read_text())]
    features = torch.tensor(np.load(root/"inputs.npy"))
    layer = worker.audio_spectrogram_transformer.encoder.layer[AUDIO_LAYER]
    samples = []
    for i, feature in enumerate(features[:AUDIO_CAL]):
        saved = {}

        def start(_m, _inp, output):
            saved["h"] = output.detach().requires_grad_(True)
            return saved["h"]

        with core.hook(layer, start):
            logits = worker(feature[None]).logits
        samples.append(core.grad_rows(logits[0, classes], saved["h"], slice(2, None)))
        print(f"audio lens: clip {i+1}/{AUDIO_CAL}", flush=True)
    np.save(root / "audio.npy", np.asarray(samples))
    np.save(root / "audio_static.npy", worker.classifier.dense.weight[classes].detach().numpy())


@torch.inference_mode()
def evaluate(root, modality):
    from transformers import ASTForAudioClassification, AutoModelForCausalLM

    rows = json.loads((root / "concepts.json").read_text())
    n_fit = len(rows) - len(HELD_OUT)
    keys = ("lm_late", "audio") if modality == "audio" else ("audio", "lm_mid")
    src, dst = [np.load(root / f"{k}.npy").mean(0).astype(np.float64) for k in keys]
    directions, penalty = core.fit_directions(src, dst, n_fit)
    keys = ("lm_static", "audio_static") if modality == "audio" else ("audio_static", "lm_static")
    sa, sb = [np.load(root / f"{k}.npy").astype(np.float64) for k in keys]
    sa -= sa[:n_fit].mean(0)
    sb -= sb[:n_fit].mean(0)
    directions["static_rotation"] = core.unit_rows(sa[n_fit:] @ core.rotation(sa[:n_fit], sb[:n_fit])).astype(np.float32)
    captured = []
    if modality == "audio":
        worker = ASTForAudioClassification.from_pretrained(root/"model", attn_implementation="eager").eval()
        backbone = worker.audio_spectrogram_transformer
        blocks, start = backbone.encoder.layer, AUDIO_LAYER+1
        data = [x[None] for x in torch.tensor(np.load(root/"inputs.npy"))[AUDIO_CAL:]]
        targets = [r["id"] for r in rows[n_fit:]]
        changed_positions = slice(2, None)

        def forward(x):
            return worker(x).logits[:, None, :]

        def suffix(x, _kwargs):
            for block in blocks[start:]:
                x = block(x)
            h = backbone.layernorm(x)
            return worker.classifier((h[:, :1] + h[:, 1:2]) / 2)
    else:
        worker = AutoModelForCausalLM.from_pretrained(root.parent/"pythia", dtype=torch.float32,
                                                     attn_implementation="eager").eval()
        backbone = worker.gpt_neox
        blocks, start = backbone.layers, core.LM_MID+1
        texts = json.loads((root.parent/"texts.json").read_text())
        data = [torch.tensor([ids]) for _, ids in texts[core.N_TEXT_CAL:]]
        targets = list(range(n_fit, len(rows)))
        words = worker.embed_out.weight[[c["token"] for c in rows]]
        changed_positions = slice(16, None)

        def forward(x):
            return backbone(x, use_cache=False).last_hidden_state[:, 16:] @ words.T

        def suffix(x, kwargs):
            for block in blocks[start:]:
                x = block(x, **kwargs)[0]
            return backbone.final_layer_norm(x)[:, 16:] @ words.T

    def save(_m, args, kwargs):
        captured.append((args[0], kwargs))

    with core.hook(blocks[start], save, pre=True):
        original = [forward(x) for x in data]
    states = torch.cat([h[:, changed_positions] for h, _ in captured], dim=1)
    center = states.mean((0,1)) if modality == "lm" else 0
    scale = (states-center).norm(dim=-1).median().item()
    records = {k:[] for k in directions}
    for idx, (h, kwargs) in enumerate(captured):
        torch.testing.assert_close(suffix(h, kwargs), original[idx], atol=1e-5, rtol=1e-5)
        for name, vectors in directions.items():
            steered = h.expand(len(vectors), -1, -1).clone()
            steered[:, changed_positions] += scale * torch.tensor(vectors[:, None, :])
            records[name].append(core.metrics(suffix(steered, kwargs), original[idx], targets))
        print(f"{modality}: held-out input {idx+1}/{len(data)}",flush=True)
    result = {"ridge_penalty":penalty, "input_count":len(data), "per_input":records,
              "cka":core.debiased_cka(src,dst),
              "shuffled_cka":core.debiased_cka(src,dst[np.random.default_rng(core.SEED).permutation(len(dst))])}
    if modality == "audio":
        labels = worker.config.id2label
        expected = json.loads((root/"clips.json").read_text())[AUDIO_CAL:]
        result["clean_correct"] = sum(labels[int(logits.argmax())] == c["word"] for logits,c in zip(original,expected))
    (root/f"{modality}_evaluation.json").write_text(json.dumps(result,indent=2)+"\n")


def summarize(root):
    concepts = json.loads((root/"concepts.json").read_text())
    with (root/"speech_test.parquet").open("rb") as source:
        digest = hashlib.file_digest(source,"sha256").hexdigest()
    payload = {"concepts":concepts, "fit_count":len(concepts)-len(HELD_OUT),
               "test_concepts":sorted(HELD_OUT), "clips":json.loads((root/"clips.json").read_text()),
               "audio_checkpoint":"MIT/ast-finetuned-speech-commands-v2@315b0b847a3ca207e68b718503ad72066612eacd",
               "speech_dataset":"google/speech_commands@a751309c0fd613e8a5d30d77900f30e8b42bc2da v0.02/test",
               "speech_test_sha256":digest,
               "directions":{}}
    for modality in ("audio","lm"):
        item = json.loads((root/f"{modality}_evaluation.json").read_text())
        item["means"] = {name:{k:float(np.mean([r[k] for r in v])) for k in v[0]}
                         for name,v in item["per_input"].items()}
        diff = np.asarray([r["lift"] for r in item["per_input"]["rotation"]])-np.asarray(
            [r["lift"] for r in item["per_input"]["shuffled"]])
        rng = np.random.default_rng(core.SEED)
        samples = [diff[rng.integers(len(diff),size=len(diff))][:,rng.integers(diff.shape[1],size=diff.shape[1])].mean()
                   for _ in range(2000)]
        item["rotation_minus_shuffled_ci95"] = np.quantile(samples,[.025,.975]).tolist()
        payload["directions"][modality] = item
        print(modality, item["means"], item["rotation_minus_shuffled_ci95"],flush=True)
    Path("outputs/results_jspace_audio.json").write_text(json.dumps(payload,indent=2)+"\n")


def main():
    stages = {"inputs":inputs, "language_lenses":language_lenses, "audio_lens":audio_lens,
              "eval_audio":lambda r:evaluate(r,"audio"), "eval_lm":lambda r:evaluate(r,"lm"),
              "summarize":summarize}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=stages,required=True)
    parser.add_argument("--checkpoint-dir",type=Path,default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    stages[args.stage](args.checkpoint_dir)


if __name__ == "__main__":
    main()
