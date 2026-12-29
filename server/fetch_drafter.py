"""Download and convert a draft model. The full model then replies faster, see the guide.

Usage: xpu-env/bin/python server/fetch_drafter.py [qwen3-8b | inkling-2-mini]   (default: qwen3-8b)

It writes gguf/draft/<model name>.dflash2.gguf, which gguf_engine.py then loads with every
model file whose name starts with <model name>. While it runs it needs about twice the
download in free space: 2.3 GB for Qwen3-8B, 1 GB for Inkling 2 Mini.
Weights: RedHatAI/Qwen3-8B-speculator.dflash2 and incoai/Inkling-2-Mini-DFlash2 (both Apache 2.0).
"""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "gguf/draft"
MODELS = {
    "qwen3-8b": {
        "out": "Qwen3-8B.dflash2.gguf",
        "draft": "RedHatAI/Qwen3-8B-speculator.dflash2",
        "target": "Qwen/Qwen3-8B",
        "target_files": ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                         "merges.txt"],
        "flatten": True,
    },
    "inkling-2-mini": {
        "out": "Inkling-2-Mini.dflash2.gguf",
        "draft": "incoai/Inkling-2-Mini-DFlash2",
        "target": "thinkingmachines/Inkling-2-Mini",
        "target_files": ["config.json", "tokenizer.json", "tokenizer_config.json",
                         "special_tokens_map.json", "chat_template.jinja",
                         "model.safetensors.index.json"],
        # the converter copies this one from the full model
        "target_tensor": "model.llm.embed_norm.weight",
    },
}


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


def fetch_range(url: str, start: int, size: int) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + size - 1}"})
    with urllib.request.urlopen(request) as r:
        if r.status != 206:
            sys.exit("The server sent the whole file instead of a part of it, stopping")
        data = r.read()
    if len(data) != size:
        sys.exit("A download was cut short, run this again")
    return data


def fetch_tensor(repo: str, name: str, folder: Path) -> None:
    """Fetch one tensor of a large model, and point the model's index at it."""
    index = folder / "model.safetensors.index.json"
    listing = json.loads(index.read_text())
    url = f"https://huggingface.co/{repo}/resolve/main/{listing['weight_map'][name]}"
    print(f"Downloading {name} from {repo}", flush=True)
    header_size = struct.unpack("<Q", fetch_range(url, 0, 8))[0]
    tensor = json.loads(fetch_range(url, 8, header_size))[name]
    start, end = tensor["data_offsets"]
    data = fetch_range(url, 8 + header_size + start, end - start)
    header = json.dumps({name: {**tensor, "data_offsets": [0, len(data)]}}).encode()
    header += b" " * (-len(header) % 8)
    (folder / "one.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + data)
    listing["weight_map"] = {name: "one.safetensors"}
    index.write_text(json.dumps(listing))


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
    name = sys.argv[1].lower() if len(sys.argv) > 1 else "qwen3-8b"
    if name not in MODELS:
        sys.exit(f"Unknown model {name}. Choose one of: {', '.join(MODELS)}")
    m = MODELS[name]
    out = FOLDER / m["out"]
    if out.exists():
        print(f"{out} is already there")
        return
    FOLDER.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="fetch-", dir=FOLDER))
    try:
        fetch(m["draft"], ["config.json", "model.safetensors"], work / "draft")
        fetch(m["target"], m["target_files"], work / "target")
        if "target_tensor" in m:
            fetch_tensor(m["target"], m["target_tensor"], work / "target")
        if m.get("flatten"):
            flatten(work / "draft")
        subprocess.run([sys.executable, ROOT / "llama.cpp/convert_hf_to_gguf.py", work / "draft",
                        "--target-model-dir", work / "target", "--outtype", "bf16",
                        "--outfile", work / "out.gguf"],
                       check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        (work / "out.gguf").rename(out)
        print(f"Wrote {out}")
    finally:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
