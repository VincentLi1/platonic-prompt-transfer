"""Six directed J-space tests using one text, vision and environmental audio model."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import jspace_replication as core


ROOT = Path("work/jspace/triangle")
AUDIO_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
ESC_REV = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
AUDIO_FRAMES = 512
AUDIO_CAL = 4
# Text alias, ImageNet class ID, AudioSet class ID.
CONCEPTS = (
    ("pig",341,93),("goose",99,106),("cricket",312,127),("fly",308,129),
    ("bee",309,131),("organ",687,155),("drum",541,164),("violin",889,191),
    ("sax",776,197),("bell",494,200),("canoe",472,303),("whistle",902,402),
    ("printer",742,415),("hammer",587,419),("television",851,524),("radio",754,525),
    ("ambulance",407,324),("vacuum",882,377),
)
TEST = {"goose","cricket","violin","printer","radio","ambulance"}
CLIPS = (
    (1,"rain"),(1,"crackling_fire"),(1,"sheep"),(1,"clock_alarm"),
    (5,"sea_waves"),(5,"wind"),(5,"clapping"),(5,"engine"),(5,"keyboard_typing"),(5,"rooster"),
)


def prepare(root):
    import requests
    from scipy.signal import resample_poly
    import soundfile as sf
    from transformers import ASTFeatureExtractor, AutoTokenizer

    base = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC_REV}"
    source = sorted(csv.DictReader((root/"esc50.csv").open()), key=lambda r:r["filename"])
    paths = []
    for fold,category in CLIPS:
        row = next(r for r in source if int(r["fold"])==fold and r["category"]==category)
        path = root / "clips" / row["filename"]
        if not path.exists():
            response = requests.get(f"{base}/audio/{row['filename']}",timeout=25)
            response.raise_for_status()
            path.write_bytes(response.content)
        paths.append(path)
    waves = []
    for path in paths:
        wave, rate = sf.read(path,dtype="float32")
        assert rate==44100 and wave.ndim==1
        waves.append(resample_poly(wave,160,441))
    extractor = ASTFeatureExtractor.from_pretrained(root/"model", max_length=AUDIO_FRAMES)
    features = extractor(waves, sampling_rate=16000, return_tensors="pt").input_values
    assert tuple(features.shape[1:])==(AUDIO_FRAMES,128)
    np.save(root/"audio_inputs.npy",features.numpy())
    (root/"clips.json").write_text(json.dumps([{"fold":f,"label":c,"file":p.name}
                                                for (f,c),p in zip(CLIPS,paths)],indent=2)+"\n")
    tokenizer = AutoTokenizer.from_pretrained(root.parent/"pythia")
    v_names = json.loads((root.parent/"deit/config.json").read_text())["id2label"]
    a_names = json.loads((root/"model/config.json").read_text())["id2label"]
    rows = []
    for word,vision,audio in sorted(CONCEPTS,key=lambda x:(x[0] in TEST,x[0])):
        ids = tokenizer.encode(" "+word,add_special_tokens=False)
        assert len(ids)==1,(word,ids)
        rows.append({"word":word,"token":ids[0],"vision":vision,"audio":audio,
                     "vision_label":v_names[str(vision)],"audio_label":a_names[str(audio)]})
    (root/"concepts.json").write_text(json.dumps(rows,indent=2)+"\n")


def audio_worker(root):
    from transformers import ASTForAudioClassification

    worker = ASTForAudioClassification.from_pretrained(root/"model",attn_implementation="eager").eval()
    embeds = worker.audio_spectrogram_transformer.embeddings
    freq, time = embeds.get_shape(worker.config)
    steps = (AUDIO_FRAMES-worker.config.patch_size)//worker.config.time_stride+1
    positions = embeds.position_embeddings.detach()
    special = positions[:, :2]
    patches = positions[:, 2:].reshape(1,freq,time,-1)[:, :, :steps].flatten(1,2)
    embeds.position_embeddings = torch.nn.Parameter(torch.cat((special,patches),dim=1),requires_grad=False)
    return worker.requires_grad_(False)


def read_model(root, kind):
    from transformers import AutoModelForCausalLM, ViTForImageClassification

    if kind=="audio":
        m = audio_worker(root)
        model = m.audio_spectrogram_transformer
        return m, model.encoder.layer, core.VIT_LATE
    if kind=="vision":
        m = ViTForImageClassification.from_pretrained(root.parent/"deit",attn_implementation="eager").eval()
        return m.requires_grad_(False), m.vit.encoder.layer, core.VIT_LATE
    m = AutoModelForCausalLM.from_pretrained(root.parent/"pythia",dtype=torch.float32,
                                             attn_implementation="eager").eval()
    return m.requires_grad_(False), m.gpt_neox.layers, core.LM_MID


def inputs(root, kind):
    if kind=="audio":
        values = [v[None] for v in torch.tensor(np.load(root/"audio_inputs.npy"))]
        return values[:AUDIO_CAL],values[AUDIO_CAL:]
    if kind=="vision":
        _, pixels = core.image_inputs(root.parent)
        values = [x[None] for x in pixels]
        return values[:core.N_IMAGE_CAL], values[core.N_IMAGE_CAL:]
    values = [torch.tensor([ids]) for _,ids in json.loads((root.parent/"texts.json").read_text())]
    return values[:core.N_TEXT_CAL], values[core.N_TEXT_CAL:]


def lens(root, kind):
    rows = json.loads((root/"concepts.json").read_text())
    model, blocks, depth = read_model(root, kind)
    cal,_ = inputs(root,kind)
    if kind=="text":
        texts=[(i,x[0].tolist()) for i,x in enumerate(cal)]
        core.compute_lm_lenses(root,model,rows,texts)
        return
    ids = [r[kind] for r in rows]
    patch_start = 2 if kind=="audio" else 1
    results = []
    for i,value in enumerate(cal):
        saved = {}

        def capture(_m,_args,output):
            saved["h"] = output.detach().requires_grad_(True)
            return saved["h"]

        with core.hook(blocks[depth],capture):
            logits = model(value).logits
        results.append(core.grad_rows(logits[0,ids],saved["h"],slice(patch_start,None),batch_size=2))
        print(f"{kind} calibration input {i+1}/{len(cal)}",flush=True)
    np.save(root/f"{kind}.npy",np.asarray(results))


@torch.inference_mode()
def evaluate(root, kind):
    rows = json.loads((root/"concepts.json").read_text())
    n_fit = len(rows)-len(TEST)
    receiver = "lm_mid" if kind=="text" else kind
    load = lambda key: np.load(root/f"{key}.npy").mean(0).astype(np.float64)
    target = load(receiver)
    candidates = {}
    for donor in ("text","vision","audio"):
        if donor!=kind:
            source = load("lm_late" if donor=="text" else donor)
            maps,_ = core.fit_directions(source,target,n_fit)
            candidates[donor] = {name:maps[name] for name in ("rotation","shuffled","ridge")}
    candidates["receiver"] = {"native":maps["self"]}
    model, blocks, depth = read_model(root,kind)
    _,test = inputs(root,kind)
    captured = []
    positions = slice({"audio":2,"vision":1,"text":16}[kind],None)
    targets = list(range(n_fit,len(rows))) if kind=="text" else [r[kind] for r in rows[n_fit:]]

    def capture(_m,args,kwargs):
        captured.append((args[0],kwargs))

    def normal(x):
        if kind=="text":
            return model.gpt_neox(x,use_cache=False).last_hidden_state[:,16:] @ words.T
        return model(x).logits[:,None,:]

    if kind=="text":
        words=model.embed_out.weight[[r["token"] for r in rows]]
    with core.hook(blocks[depth+1],capture,pre=True):
        baselines = [normal(x) for x in test]

    def suffix(h,kwargs):
        for block in blocks[depth+1:]:
            h = block(h,**kwargs)
            if kind=="text":
                h=h[0]
        if kind=="text":
            return model.gpt_neox.final_layer_norm(h)[:,16:] @ words.T
        if kind=="vision":
            return model.classifier(model.vit.layernorm(h)[:,:1])
        h=model.audio_spectrogram_transformer.layernorm(h)
        return model.classifier(h[:,:2].mean(dim=1,keepdim=True))

    states=torch.cat([h[:,positions] for h,_ in captured],dim=1)
    center=states.mean((0,1)) if kind=="text" else 0
    scale=(states-center).norm(dim=-1).median().item()
    output={}
    for i,(h,kwargs) in enumerate(captured):
        baseline=baselines[i]
        torch.testing.assert_close(suffix(h,kwargs),baseline,atol=1e-5,rtol=1e-5)
        for donor,variants in candidates.items():
            for method,vectors in variants.items():
                steered=h.expand(len(vectors),-1,-1).clone()
                steered[:,positions]+=scale*torch.tensor(vectors[:,None,:])
                records=core.metrics(suffix(steered,kwargs),baseline,targets)
                output.setdefault(donor,{}).setdefault(method,[]).append(records)
        print(f"{kind} held-out input {i+1}/{len(captured)}",flush=True)
    (root/f"{kind}_eval.json").write_text(json.dumps(output,indent=2)+"\n")


def summarize(root):
    r = {"concepts":json.loads((root/"concepts.json").read_text()),"fit_count":len(CONCEPTS)-len(TEST),
         "held_out":sorted(TEST),"audio_clips":json.loads((root/"clips.json").read_text()),
         "audioset_checkpoint":AUDIO_MODEL,"esc_revision":ESC_REV,"audio_frames":AUDIO_FRAMES,
         "directions":{}}
    for target in ("text","vision","audio"):
        data = json.loads((root/f"{target}_eval.json").read_text())
        for donor,variants in data.items():
            key=f"{donor}→{target}"
            means={name:{k:float(np.mean([x[k] for x in items])) for k in items[0]}
                   for name,items in variants.items()}
            entry={"means":means,"per_input":variants}
            if "rotation" in variants:
                diffs = np.array([x["lift"] for x in variants["rotation"]])-np.array(
                    [x["lift"] for x in variants["shuffled"]])
                rng=np.random.default_rng(core.SEED)
                draws=[diffs[rng.integers(diffs.shape[0],size=diffs.shape[0])][
                    :,rng.integers(diffs.shape[1],size=diffs.shape[1])].mean() for _ in range(2000)]
                entry["rotation_minus_shuffled"]={"mean":float(diffs.mean()),"ci95":np.quantile(draws,[.025,.975]).tolist()}
            r["directions"][key]=entry
            print(key,means,entry.get("rotation_minus_shuffled",""),flush=True)
    Path("outputs/results_jspace_triangle.json").write_text(json.dumps(r,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True)
    parser.add_argument("--checkpoint-dir",type=Path,default=ROOT)
    args=parser.parse_args()
    torch.set_num_threads(4)
    root=args.checkpoint_dir
    if args.stage=="prepare":
        prepare(root)
    elif args.stage=="summarize":
        summarize(root)
    else:
        mode,kind=args.stage.split("_")
        (lens if mode=="lens" else evaluate)(root,kind)


if __name__=="__main__":
    main()
