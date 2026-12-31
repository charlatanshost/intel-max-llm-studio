"""
The models Studio offers, and what is known about any model on Hugging Face:
its kind, its downloadable versions, and whether it can run on this card.

Facts come from Hugging Face when the page asks, so sizes and downloads are current.
Only the choice of popular models is written down here.
"""

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import full_models
import gguf_file

# Popular models that the engine supports and that fit a 48 GB card, chosen 2026-12-29 by
# downloads. TESTED ones have been run on a Max 1100 by this project; the others have not.
POPULAR = """
unsloth/Qwen4-35B-A3B-GGUF
unsloth/Qwen3.8-27B-GGUF
unsloth/Qwen3.6-35B-A3B-GGUF
unsloth/Qwen3.5-9B-GGUF
unsloth/Qwen3.5-4B-GGUF
unsloth/Qwen3.5-2B-GGUF
Qwen/Qwen3-8B-GGUF
unsloth/Qwen3-14B-GGUF
unsloth/Qwen3-32B-GGUF
unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF
unsloth/Qwen3-4B-Instruct-2507-GGUF
unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF
unsloth/Qwen2.5-Coder-14B-Instruct-GGUF
unsloth/Qwen2.5-Coder-7B-Instruct-GGUF
unsloth/gemma-4-31B-it-GGUF
unsloth/gemma-4-26B-A4B-it-GGUF
unsloth/gemma-4-12b-it-GGUF
unsloth/gemma-4-E4B-it-GGUF
unsloth/gemma-4-E2B-it-GGUF
unsloth/Muse-Glimmer-1.5-30B-GGUF
ggml-org/Inkling-2-Mini-GGUF
unsloth/gpt-oss-20b-GGUF
bartowski/Meta-Llama-3.1-8B-Instruct-GGUF
bartowski/Llama-3.2-3B-Instruct-GGUF
unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF
unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF
unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF
unsloth/Ministral-3-14B-Instruct-2512-GGUF
unsloth/Ministral-3-8B-Instruct-2512-GGUF
unsloth/phi-4-GGUF
unsloth/Phi-4-mini-instruct-GGUF
unsloth/GLM-4.7-Flash-GGUF
unsloth/Nemotron-3-Nano-30B-A3B-GGUF
unsloth/granite-4.0-h-small-GGUF
LiquidAI/LFM2.5-24B-A2B-GGUF
ornith-ai/Ornith-1.5-9B-GGUF
ornith-ai/Ornith-1.5-35B-A3B-GGUF
openbmb/MiniCPM5-2B-GGUF
ByteDance/Ouro-2.6B-Thinking
Qwen/Qwen3-8B
""".split()
TESTED = {"unsloth/qwen4-35b-a3b-gguf", "qwen/qwen3-8b-gguf", "ggml-org/inkling-2-mini-gguf",
          "bytedance/ouro-2.6b-thinking", "qwen/qwen3-8b"}

# The family a model belongs to, from its name. Changed versions by others belong to it too.
FAMILIES = [("deepseek", "DeepSeek"), ("ornith", "Ornith"), ("qwen", "Qwen"), ("gemma", "Gemma"),
            ("gpt-oss", "GPT-OSS"), ("muse", "Muse"), ("stral", "Mistral"), ("llama", "Llama"),
            ("inkling", "Inkling"), ("phi-", "Phi"), ("glm", "GLM"), ("nemotron", "Nemotron"),
            ("granite", "Granite"), ("lfm", "LFM"), ("minicpm", "MiniCPM"), ("ouro", "Ouro"),
            ("smollm", "SmolLM")]
LOOPED = {"ouro", "inkling2_loop"}
MOE = {"gpt-oss", "deepseek2", "lfm2moe", "inkling2", "inkling2_loop", "granitehybrid",
       "qwen4exp", "gpt_oss"}

# Kept free on the card for the context and working memory, on top of the model itself.
HEADROOM = 6e9
# The versions worth offering, by name in the file. Lower ones lose too much quality.
LABEL = re.compile(r"[-._]((?:UD-)?(?:I?Q[1-8](?:_[A-Z0-9]+)*|MXFP4(?:_MOE)?|BF16|F16|F32))$", re.I)
COMMON = re.compile(r"(UD-)?(Q4_K_M|Q4_K_XL|Q5_K_M|Q6_K|Q8_0|MXFP4(_MOE)?|BF16|F16)", re.I)
SHARD = re.compile(r"-(\d{5})-of-(\d{5})$")
# Files that go with a model but are not one: image parts, draft models and adapters.
EXTRA = re.compile(r"mmproj|imatrix|lora|engram|vision|(^|[/_.-])(dflash2?|dspark|eagle3?|draft|ple)[_.-]|(^|/)mtp[-/]", re.I)

ARCHES = Path(__file__).resolve().parent.parent / "llama.cpp/src/llama-arch.cpp"


def engine_arches() -> set[str]:
    """Model types the built llama.cpp knows, from its own source. Empty if that is gone."""
    try:
        return set(re.findall(r'\{ *LLM_ARCH_\w+, *"([^"(]+)"', ARCHES.read_text()))
    except OSError:
        return set()


def versions(files: list[tuple[str, int]], params: int = 0) -> list[dict]:
    """The versions in a repository: [{label, files, size}], smallest first. A large
    version can be split over several files, which only work together."""
    found: dict[str, dict] = {}
    for name, size in files:
        if not name.endswith(".gguf") or EXTRA.search(name):
            continue
        stem = name[:-len(".gguf")]
        shard = SHARD.search(stem)
        base = SHARD.sub("", stem)
        label = LABEL.search(base)
        v = found.setdefault(base, {"label": label[1].upper() if label else base.split("/")[-1],
                                    "files": [], "size": 0, "parts": int(shard[2]) if shard else 1})
        v["files"].append(name)
        v["size"] += size or 0
    # A file with under 1.5 bits per parameter is only a part of the model.
    whole = [v for v in found.values()
             if len(v["files"]) == v.pop("parts") and v["size"] * 8 >= params * 1.5]
    offered = [v for v in whole if COMMON.fullmatch(v["label"])] or whole
    labels = [v["label"] for v in offered]
    for v in offered:
        v["files"].sort()
        if labels.count(v["label"]) > 1:
            v["label"] = SHARD.sub("", v["files"][0].split("/")[-1][:-len(".gguf")])
    return sorted(offered, key=lambda v: v["size"])


def vision_part(files: list[tuple[str, int]]) -> dict | None:
    """The file that lets the model see pictures: {file, size}. It is small, so take it at 16 bits."""
    found = [(n, s or 0) for n, s in files if n.lower().endswith(".gguf") and "/" not in n and "mmproj" in n.lower()]
    for kind in (r"[-._]F16\.", r"BF16\.", r"Q8_0\.", r""):
        for n, s in sorted(found, key=lambda x: x[1]):
            if re.search(kind, n, re.I):
                return {"file": n, "size": s}
    return None


def kinds(repo: str, arch: str | None, template: str, tags) -> list[str]:
    """What the model is for. From its name, type and chat template, so a guess for some."""
    name, out = repo.split("/")[-1].lower(), []
    if re.search(r"code|devstral|starcoder", name):
        out.append("coding")
    if re.search(r"enable_thinking|reasoning_effort", template) or \
            re.search(r"\br1\b|thinking|reasoning", name):
        out.append("reasoning")
    if re.search(r"-a\d+(\.\d+)?b", name) or "moe" in (arch or "") or arch in MOE or "moe" in tags:
        out.append("moe")
    if arch in LOOPED:
        out.append("looped")
    if "coding" not in out:
        out.insert(0, "chat")
    return out


def family(repo: str) -> str:
    name = repo.split("/")[-1].lower()
    return next((who for key, who in FAMILIES if key in name), "Other")


def describe(m, vram: int, disk: int, transformers_arches, system: int = 0) -> dict:
    """One Hugging Face model as the page shows it."""
    tags, gguf, cfg = set(m.tags or []), m.gguf or {}, m.config or {}
    files = [(s.rfilename, s.size or 0) for s in m.siblings or []]
    out = {
        "repo": m.id, "downloads": m.downloads, "gated": bool(m.gated),
        "family": family(m.id), "tested": m.id.lower() in TESTED,
        "created": m.created_at.timestamp() if m.created_at else 0,
        "custom_code": False, "problem": None, "versions": [], "vision": None,
    }
    if "gguf" in tags or gguf:
        arch, known = gguf.get("architecture"), engine_arches()
        out.update(format="gguf", arch=arch, params=gguf.get("total") or 0,
                   context=gguf.get("context_length"), versions=versions(files, gguf.get("total") or 0))
        template = gguf.get("chat_template") or ""
        out["vision"] = vision_part(files)
        for v in out["versions"]:
            over = v["size"] + HEADROOM - vram if vram else 0
            v["spill"] = max(0, over)       # goes in system memory, if the owner allows that much
            # By name, which is all the list has. The file itself is looked at before a download.
            v["odd"] = bool(gguf_file.odd_name(v["files"][0]))
            v["problem"] = (gguf_file.problem(v["files"][0]) if v["odd"]
                            else "Too large for this card" if over > system
                            else "Not enough free disk space" if v["size"] > disk else None)
        if not out["versions"]:
            out["problem"] = "No complete GGUF model in this repository"
        elif not arch:
            out["problem"] = "Hugging Face does not say what type of model this is, so it cannot be checked"
        elif known and arch not in known:
            out["problem"] = f"Model type {arch} is not supported by the engine"
        elif all(v["problem"] for v in out["versions"]):
            out["problem"] = next((v for v in out["versions"] if not v["odd"]), out["versions"][0])["problem"]
        out["size"] = min((v["size"] for v in out["versions"]), default=0)
    else:
        st = m.safetensors
        counts = (st.parameters if st else None) or {}
        # Some repos publish a wrong total, so trust whichever is larger.
        params = max((st.total if st else 0) or 0, sum(counts.values()))
        width = {"F64": 8, "I64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2}
        size = int(sum(n * width.get(k, 1) for k, n in counts.items()))
        arch, custom = cfg.get("model_type"), "custom_code" in tags
        if re.search(r"dflash|eagle|dspark|-mtp", m.id, re.I):
            out["problem"] = "A draft model, which only works together with another model"
        elif not counts:
            out["problem"] = "No model weights that this server can read"
        elif cfg.get("quantization_config") or "mlx" in tags:
            out["problem"] = "Compressed in a format this server cannot run. Look for a GGUF version"
        elif arch and arch not in transformers_arches and not custom:
            out["problem"] = f"Model type {arch} is not supported by the installed transformers"
        elif vram and params * 2 * 1.1 > vram:
            out["problem"] = "Too large for this card at full size. Look for a GGUF version"
        elif size > disk:
            out["problem"] = "Not enough free disk space"
        template = str((cfg.get("tokenizer_config") or {}).get("chat_template") or "")
        out.update(format="full", arch=arch, params=params, size=size, custom_code=custom)
    out["kinds"] = kinds(m.id, out["arch"], template, tags) + (["vision"] if out["vision"] else [])
    return out


def details(repos: list[str]) -> list:
    """Full Hugging Face records, in the same order. Missing ones are left out."""
    from huggingface_hub import HfApi
    api = HfApi()

    def one(repo):
        try:
            return api.model_info(repo, files_metadata=True, timeout=10)
        except Exception:                                        # noqa: BLE001
            return None
    with ThreadPoolExecutor(10) as pool:
        return [m for m in pool.map(one, repos) if m]


def originals(found: list, transformers_arches) -> dict:
    """Copies among these records that hold the same weights as another model but add their own
    code, which the library does not need: {copy's name: record of the original}."""
    base = {m.id: b for m in found
            if "custom_code" in (m.tags or []) and (m.config or {}).get("model_type") in transformers_arches
            and (b := full_models.base_of(m.card_data)) and b != m.id}
    records = {m.id: m for m in details(sorted(set(base.values())))} if base else {}
    return {m.id: o for m in found if (o := records.get(base.get(m.id)))
            and full_models.same_weights(m, o) and not full_models.has_code(o)}


_popular: tuple[float, list] = (0.0, [])
_popular_lock = threading.Lock()


def popular() -> list:
    """The popular models. Asked again after an hour; kept if Hugging Face is unreachable."""
    global _popular
    with _popular_lock:
        if time.time() - _popular[0] > 3600:
            if fresh := details(POPULAR):
                _popular = (time.time(), fresh)
        return _popular[1]


def search(q: str, limit: int) -> list:
    """GGUF and full-size matches, most downloaded first. A pasted owner/name comes first."""
    from huggingface_hub import HfApi
    api = HfApi()
    chat = {None, "text-generation", "image-text-to-text", "any-to-any"}

    def gguf():
        found = api.list_models(search=q, filter="gguf", sort="downloads", limit=limit * 2,
                                expand=["pipeline_tag", "downloads"])
        return [m for m in found if m.pipeline_tag in chat][:limit]

    def full():
        found = api.list_models(search=q, pipeline_tag="text-generation", sort="downloads",
                                limit=limit, expand=["tags", "downloads"])
        return [m for m in found if "gguf" not in (m.tags or [])][:limit // 2]
    with ThreadPoolExecutor(2) as pool:
        parts = [pool.submit(gguf), pool.submit(full)]
        found = [m for p in parts for m in p.result()]
    names = [m.id for m in sorted(found, key=lambda m: -(m.downloads or 0))]
    if re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", q):
        names.insert(0, q)
    return details(list(dict.fromkeys(names)))
