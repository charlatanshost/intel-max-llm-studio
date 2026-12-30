"""
Loads full-size models with PyTorch, so that they work the first time.

The library's own code for a model comes first. Code that came with a model runs only when the
library cannot do it. Every weight must have a place in the model, or it does not run at all.

Some models are copies of another one: the same weights, with settings or code somebody changed.
When such a copy cannot load, the settings of the original are fetched. The weights stay.
"""

import filecmp
import hashlib
import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WEIGHTS = (".safetensors", ".bin")
SETTINGS = ["*.json", "*.jinja", "*.txt", "*.model"]
REPLACED = "replaced-files"


class CannotLoad(RuntimeError):
    """Says what is wrong with a model and what to do about it."""


class DoesNotFit(CannotLoad):
    pass


def config(path: Path) -> dict:
    try:
        return json.loads((path / "config.json").read_text())
    except (OSError, ValueError) as exc:
        raise CannotLoad("Its config.json is missing or damaged. Delete the model and download it again.") from exc


def native(cfg: dict) -> bool:
    """Whether the library has its own code for this model."""
    import transformers
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    names = cfg.get("architectures") or []
    return cfg.get("model_type") in CONFIG_MAPPING_NAMES and all(hasattr(transformers, n) for n in names)


def read(path: Path, own_code: bool):
    """One attempt. Returns the tokenizer and the model, in system memory."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=own_code)
    if getattr(cfg, "pad_token_id", None) is None:
        eos = getattr(cfg, "eos_token_id", None)
        if isinstance(eos, (list, tuple)):
            eos = eos[0] if eos else None
        cfg.pad_token_id = eos if eos is not None else 0
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=own_code)
    # Code that comes with a model may only know the plain attention.
    how = {"attn_implementation": "eager"} if own_code else {}
    model, info = AutoModelForCausalLM.from_pretrained(
        path, config=cfg, dtype=torch.bfloat16, trust_remote_code=own_code, output_loading_info=True, **how)
    lost = sorted(info["missing_keys"]) + sorted(str(k[0]) for k in info["mismatched_keys"])
    if lost:
        raise DoesNotFit(f"{len(lost)} parts of the model have no matching weights, such as {lost[0]}.")
    return tok, model


def load(path: Path, log=print, older=None):
    """The tokenizer and the model, in system memory. Raises CannotLoad.
    older(path) runs a model whose own code needs the older library; its result is returned."""
    cfg = config(path)
    known, brings_code = native(cfg), bool(cfg.get("auto_map"))
    if not known and not brings_code:
        raise CannotLoad(f"Studio does not support the model type {cfg.get('model_type') or 'of this model'} yet. "
                         "Look for a GGUF version of it, or update Studio.")
    why = None
    if known:
        try:
            return read(path, False)
        except MemoryError:
            raise
        except Exception as exc:                                 # noqa: BLE001
            why = exc
            log(f"{path.name}: {_line(exc)}")
        if original := repair(path, log):
            try:
                log(f"{path.name}: using the settings of {original}")
                return read(path, False)
            except Exception as exc:                             # noqa: BLE001
                why = exc
    cfg = config(path)
    if brings_code and cfg.get("auto_map"):
        import older_engine
        try:
            if older and older_engine.needed(cfg):
                return older(path)
            return read(path, True)
        except (MemoryError, CannotLoad):
            raise
        except Exception as exc:                                 # noqa: BLE001
            why = why or exc
    raise CannotLoad(f"The files of this model do not work together. {_line(why)} Downloading it again will not "
                     "help. Try the model from its original publisher, or a GGUF version.") from why


def opening(tok, inputs) -> str:
    """The start of the thoughts, when the template wrote it and the model therefore does not."""
    end = tok.decode(inputs["input_ids"][0][-4:], skip_special_tokens=False)
    return "<think>\n" if end.rstrip().endswith("<think>") else ""


def cleaner(tok):
    """A function that removes special tokens from decoded text, but not the marks around the
    thoughts: some tokenizers count those as special too."""
    hidden = sorted({t for t in tok.all_special_tokens if t not in ("<think>", "</think>")}, key=len, reverse=True)
    pattern = re.compile("|".join(map(re.escape, hidden)) or "(?!)")
    return lambda text: pattern.sub("", text)


def first_words(tok, model, device: str) -> None:
    """Write a little, through the same steps as a real reply. This prepares the card, and a
    model that cannot write is found now instead of in the first chat."""
    import torch
    try:
        text = tok.apply_chat_template([{"role": "user", "content": "Write one short sentence about the sea."}],
                                       tokenize=False, add_generation_prompt=True)
    except Exception:                                            # noqa: BLE001
        raise CannotLoad("It has no chat template, so it was probably not made for chatting. "
                         "Look for a version with Instruct or Chat in its name.") from None
    try:
        inputs = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            for _ in range(2):
                model.generate(**inputs, max_new_tokens=48, do_sample=True, temperature=0.7, top_p=0.9,
                               pad_token_id=model.config.pad_token_id)
    except torch.OutOfMemoryError:
        why = "It is too large for the free memory on the card. Look for a GGUF version, which is smaller."
    except Exception as exc:                                     # noqa: BLE001
        why = f"It loaded but cannot write a reply. {_line(exc)} "
        why += "Look for a GGUF version."
    else:
        return
    raise CannotLoad(why)       # out here, so that the error does not keep the model on the card


def _line(exc) -> str:
    """The part of a library error that says what is wrong."""
    lines = [s.strip() for s in str(exc).splitlines() if s.strip()] or [type(exc).__name__]
    text = lines[1] if len(lines) > 1 and lines[0].endswith(":") else lines[0]
    text = re.sub(r"^\w+Error: ", "", text)
    return text[:300].rstrip(". ") + "."


# ---------------------------------------------------------------- copies of other models

def same_weights(copy, original) -> bool:
    """Whether two Hugging Face records hold exactly the same weight files."""
    def weights(m):
        return {s.rfilename: s.lfs.sha256 for s in m.siblings or [] if s.lfs and s.rfilename.endswith(WEIGHTS)}
    a, b = weights(copy), weights(original)
    return bool(a) and a == b


def has_code(m) -> bool:
    return any(s.rfilename.endswith(".py") for s in m.siblings or [])


def base_of(data) -> str | None:
    """The one model that a model card says this one is made from."""
    base = data.get("base_model") if data else None
    base = [base] if isinstance(base, str) else base or []
    return base[0] if len(base) == 1 else None


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def repair(path: Path, log=print) -> str | None:
    """Swap changed settings for those of the original, if the weights are the same.
    The files it replaces are kept in a folder next to them. Returns the original's name."""
    from huggingface_hub import HfApi, ModelCard, snapshot_download
    incoming = path / ".original-settings"
    try:
        repo = base_of(ModelCard.load(path / "README.md").data)
        if not repo:
            return None
        m = HfApi().model_info(repo, files_metadata=True, timeout=10)
        want = {s.rfilename: s for s in m.siblings or [] if s.rfilename.endswith(WEIGHTS)}
        have = {str(p.relative_to(path)): p for p in path.rglob("*") if p.name.endswith(WEIGHTS)}
        if not want or want.keys() != have.keys() or has_code(m) \
                or any(not s.lfs or s.size != have[n].stat().st_size for n, s in want.items()):
            return None
        log(f"{path.name}: comparing its weights with {repo}")
        with ThreadPoolExecutor(4) as pool:
            if any(got != want[n].lfs.sha256 for n, got in zip(have, pool.map(_sha256, have.values()))):
                return None
        shutil.rmtree(incoming, ignore_errors=True)
        snapshot_download(repo_id=repo, revision=m.sha, local_dir=str(incoming), allow_patterns=SETTINGS)
        if not (incoming / "config.json").exists():
            return None
    except Exception as exc:                                     # noqa: BLE001
        shutil.rmtree(incoming, ignore_errors=True)
        log(f"{path.name}: its original could not be checked: {_line(exc)}")
        return None
    shutil.rmtree(incoming / ".cache", ignore_errors=True)
    new = {str(p.relative_to(incoming)): p for p in incoming.rglob("*") if p.is_file()}
    old = [p for pattern in [*SETTINGS, "*.py"] for p in path.glob(pattern)]
    kept = path / REPLACED
    for p in old:
        if p.name in new and filecmp.cmp(p, new[p.name], shallow=False):
            continue
        kept.mkdir(exist_ok=True)
        os.replace(p, kept / p.name)
    for name, p in new.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        os.replace(p, path / name)
    shutil.rmtree(incoming, ignore_errors=True)
    return repo
