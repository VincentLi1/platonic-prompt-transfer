"""Compare within-modality, cross-modality, and native J-lens steering."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import jspace_replication as core


ROOT = Path("work/jspace")
SMOL = Path("work/smol135")
SMOL_LAYER = 20
DEIT_LAYER = 9


def shared_concepts(root):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(SMOL)
    concepts = json.loads((root/"concepts.json").read_text())
    indices, tokens = [], []
    for i, row in enumerate(concepts):
        ids = tokenizer.encode(" " + row["word"], add_special_tokens=False)
        if len(ids)==1:
            indices.append(i)
            tokens.append(ids[0])
    assert len(indices)==len(set(tokens)) and len(indices)>120
    (root/"within/indices.json").write_text(json.dumps(indices)+"\n")
    return indices,tokens,tokenizer


def lm_lens(root):
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM

    _, ids, tokenizer = shared_concepts(root)
    text_rows = pq.read_table(root/"wikitext.parquet",columns=["text"])["text"].to_pylist()
    starts = [row[0] for row in json.loads((root/"texts.json").read_text())[:core.N_TEXT_CAL]]
    worker = AutoModelForCausalLM.from_pretrained(
        SMOL,dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    model = worker.model
    # RMSNorm's learned gain is linear. As in the main J-lens, its
    # input-dependent denominator is outside the effective readout.
    readout = worker.lm_head.weight[ids] * model.norm.weight
    lens = []
    for start in starts:
        tokens = tokenizer.encode("\n".join(text_rows[start:start+16]),add_special_tokens=False)[:128]
        saved = {}

        def capture(_m,_a,output):
            saved["source"] = output.detach().requires_grad_(True)
            return saved["source"]

        def read(_m,args,_kwargs):
            saved["target"] = args[0]

        with core.hook(model.layers[SMOL_LAYER],capture),core.hook(model.norm,read,pre=True):
            model(torch.tensor([tokens]),use_cache=False)
        score = readout @ saved["target"][0].sum(dim=0)
        lens.append(core.grad_rows(score,saved["source"],slice(None),batch_size=4))
        print(f"SmolLM2 calibration {len(lens)}/{len(starts)}",flush=True)
    np.save(root/"within/lm.npy",np.asarray(lens))


def vit_lens(root, *, depth=DEIT_LAYER, subset=True):
    from transformers import ViTForImageClassification

    all_concepts = json.loads((root/"concepts.json").read_text())
    indices = (json.loads((root/"within/indices.json").read_text()) if subset
               else list(range(len(all_concepts))))
    classes = [all_concepts[i]["id"] for i in indices]
    worker = ViTForImageClassification.from_pretrained(
        root/"within/deit-small",attn_implementation="eager").eval().requires_grad_(False)
    local_labels = json.loads((root/"deit/config.json").read_text())["id2label"]
    assert all(worker.config.id2label[i] == local_labels[str(i)] for i in classes)
    _, images = core.image_inputs(root)
    lens = []
    for image in images[:core.N_IMAGE_CAL]:
        saved = {}

        def capture(_m,_args,output):
            saved["source"] = output.detach().requires_grad_(True)
            return saved["source"]

        with core.hook(worker.vit.encoder.layer[depth],capture):
            logits = worker(image[None]).logits
        lens.append(core.grad_rows(logits[0,classes],saved["source"],slice(1,None),batch_size=4))
        print(f"DeiT Small calibration {len(lens)}/{core.N_IMAGE_CAL}",flush=True)
    filename = "within/vit.npy" if subset else "grounded/vit_small.npy"
    np.save(root/filename,np.asarray(lens))


def summarize(root):
    directory = root/"within"
    indices = json.loads((directory/"indices.json").read_text())
    output = {"fit_count":sum(i<core.N_TRAIN for i in indices),
              "within_donors":{"lm":"HuggingFaceTB/SmolLM2-135M","vit":"facebook/deit-small-patch16-224"},
              "donor_layers_zero_based":{"lm":SMOL_LAYER,"vit":DEIT_LAYER},"directions":{}}
    for kind in ("lm","vit"):
        payload=json.loads((directory/f"{kind}_evaluation.json").read_text())
        records=payload["per_input"]
        a,b=[np.array([r["lift"] for r in records[k]]) for k in ("within_rotation","rotation")]
        diff=a-b
        rng=np.random.default_rng(core.SEED)
        samples=[diff[rng.integers(diff.shape[0],size=diff.shape[0])][
            :,rng.integers(diff.shape[1],size=diff.shape[1])].mean() for _ in range(2000)]
        payload["means"]={k:{field:float(np.mean([r[field] for r in v])) for field in v[0]}
                          for k,v in records.items()}
        payload["within_minus_cross"]={"mean":float(diff.mean()),"ci95":np.quantile(samples,[.025,.975]).tolist()}
        output["directions"][kind]=payload
        print(kind,payload["means"],payload["within_minus_cross"],flush=True)
    Path("outputs/results_jspace_within_modal.json").write_text(json.dumps(output,indent=2)+"\n")


def main():
    stages={"lm_lens":lm_lens,"vit_lens":vit_lens,
            "eval_lm":lambda r:core.evaluate(r,"lm",within=True),
            "eval_vit":lambda r:core.evaluate(r,"vit",within=True),"summarize":summarize}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=stages,required=True)
    parser.add_argument("--checkpoint-dir",type=Path,default=ROOT)
    args=parser.parse_args()
    torch.set_num_threads(4)
    stages[args.stage](args.checkpoint_dir)


if __name__ == "__main__":
    main()
