"""Download and convert the draft model for Qwen3-8B (about 2.3 GB, needs twice that while it runs).

Usage: xpu-env/bin/python server/fetch_drafter.py

It writes gguf/draft/Qwen3-8B.dflash2.gguf, which gguf_engine.py then loads with every
Qwen3-8B*.gguf. Weights: RedHatAI/Qwen3-8B-speculator.dflash2 (Apache 2.0).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "gguf/draft/Qwen3-8B.dflash2.gguf"
DRAFT, TARGET = "RedHatAI/Qwen3-8B-speculator.dflash2", "Qwen/Qwen3-8B"


def fetch(repo: str, names: list[str], folder: Path) -> None:
    folder.mkdir()
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main") as r:
        listed = {f["path"]: f for f in json.load(r)}
    for name in names:
        print(f"Downloading {repo}/{name}", flush=True)
        digest = hashlib.sha256()
        with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/main/{name}") as r, \
                open(folder / name, "wb") as out:
            while block := r.read(1 << 22):
                digest.update(block)
                out.write(block)
        want = listed[name].get("lfs", {}).get("oid")
        if want and want != digest.hexdigest():
            sys.exit(f"{name} arrived damaged, run this again")


def flatten(folder: Path) -> None:
    """Rewrite the config in the layout llama.cpp's converter reads."""
    c = json.loads((folder / "config.json").read_text())
    layers = c["transformer_layer_config"]
    keep = ("conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k", "mask_token_id")
    (folder / "config.json").write_text(json.dumps({
        **layers, "architectures": ["DFlash2DraftModel"], "block_size": c["block_size"],
        "rope_theta": layers["rope_parameters"]["rope_theta"], "dtype": "bfloat16",
        "dflash_config": {**{k: c[k] for k in keep},
                          "target_layer_ids": [i - 1 for i in c["aux_hidden_state_layer_ids"]]}}))


def main() -> None:
    if OUT.exists():
        print(f"{OUT} is already there")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="fetch-", dir=OUT.parent))
    try:
        fetch(DRAFT, ["config.json", "model.safetensors"], work / "draft")
        fetch(TARGET, ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                       "merges.txt"], work / "target")
        flatten(work / "draft")
        subprocess.run([sys.executable, ROOT / "llama.cpp/convert_hf_to_gguf.py", work / "draft",
                        "--target-model-dir", work / "target", "--outtype", "bf16",
                        "--outfile", work / "out.gguf"],
                       check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        (work / "out.gguf").rename(OUT)
        print(f"Wrote {OUT}")
    finally:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
