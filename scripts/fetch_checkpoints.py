"""Download the pinned checkpoints used in the bulletin and policy experiments."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from reproduce_platos_key import MODELS as SMALL_MODELS
from reproduce_published_qwen_pair import MODELS as QWEN_MODELS
from reproduce_recent_platos_key import MODELS as RECENT_MODELS


MODELS = {
    **QWEN_MODELS,
    "smol": SMALL_MODELS["smol"],
    "smol135": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    "lfm": RECENT_MODELS["lfm"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", choices=MODELS, nargs="+")
    args = parser.parse_args()
    for key in args.models:
        repo, revision = MODELS[key]
        snapshot_download(
            repo, revision=revision, local_dir=Path("work") / key,
            allow_patterns=["config.json", "model*.safetensors", "*.safetensors.index.json",
                            "*token*.json", "vocab.json", "merges.txt", "*.py"],
        )
    Path("work/qwen_pair_checkpoints").mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()
