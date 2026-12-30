"""Checks how full-size models are loaded, with tiny models on the processor. Needs no card.

    xpu-env/bin/python server/tests/full_models_test.py
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import huggingface_hub  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from tokenizers import Tokenizer, models  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

import catalog  # noqa: E402
import full_models as fm  # noqa: E402

notes = []


def tiny(path: Path) -> Path:
    cfg = Qwen3Config(vocab_size=8, hidden_size=16, intermediate_size=16, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, head_dim=8, eos_token_id=1)
    Qwen3ForCausalLM(cfg).save_pretrained(path)
    vocab = {w: i for i, w in enumerate(["<unk>", "</s>", "a", "b", "c", "d", "e", "f"])}
    PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, "<unk>"))).save_pretrained(path)
    return path


def edit(path: Path, **changes) -> None:
    f = path / "config.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), **changes}))


def fails(path: Path, *words) -> None:
    try:
        fm.load(path, notes.append)
    except fm.CannotLoad as exc:
        assert all(w in str(exc) for w in words), str(exc)
        return
    raise AssertionError(f"{path.name} loaded")


def record(repo: str, path: Path, **more):
    files = [NS(rfilename=p.name, size=p.stat().st_size,
                lfs=NS(sha256=fm._sha256(p)) if p.suffix == ".safetensors" else None)
             for p in path.iterdir() if p.is_file()]
    return NS(id=repo, sha="main", siblings=files, **more)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)

    good = tiny(tmp / "good")
    tok, model = fm.load(good, notes.append)
    assert model.dtype.is_floating_point and model.config.pad_token_id == 1
    print("ok  a normal model loads")

    lost = tiny(tmp / "lost")
    w = load_file(lost / "model.safetensors")
    del w["model.layers.1.mlp.up_proj.weight"]
    save_file(w, lost / "model.safetensors", {"format": "pt"})
    fails(lost, "1 parts of the model have no matching weights", "will not help")
    print("ok  a model with missing weights does not run")

    odd = tiny(tmp / "odd")
    edit(odd, model_type="nosuchmodel", architectures=["NoSuchForCausalLM"])
    fails(odd, "does not support the model type nosuchmodel")
    (odd / "config.json").write_text("{")
    fails(odd, "config.json is missing or damaged")
    print("ok  an unknown type and a damaged config are explained")

    own = tiny(tmp / "own")
    edit(own, model_type="owntype", architectures=["OwnForCausalLM"],
         auto_map={"AutoConfig": "own.OwnConfig", "AutoModelForCausalLM": "own.OwnForCausalLM"})
    (own / "own.py").write_text(
        "from transformers import Qwen3Config, Qwen3ForCausalLM\n"
        "class OwnConfig(Qwen3Config):\n    model_type = 'owntype'\n"
        "class OwnForCausalLM(Qwen3ForCausalLM):\n    config_class = OwnConfig\n")
    assert type(fm.load(own, notes.append)[1]).__name__ == "OwnForCausalLM"
    print("ok  a model that needs its own code uses it")

    tok, model = fm.load(own, notes.append)
    template = "{% for m in messages %}a{% endfor %}"
    for change, words in ((None, "no chat template"), (template, None), ("broken", "cannot write a reply")):
        if change:
            tok.chat_template = template
        if change == "broken":
            model.model.layers[0].mlp = None
        try:
            fm.first_words(tok, model, "cpu")
            assert words is None, words
        except fm.CannotLoad as exc:
            assert words and words in str(exc), str(exc)
    print("ok  a model that cannot write is found while loading")

    # Own code made with transformers 4 must not run on a newer version.
    edit(own, transformers_version="4.57.6")
    assert fm.load(own, notes.append, lambda p: ("older", p)) == ("older", own)
    edit(own, transformers_version="5.0.0")
    assert type(fm.load(own, notes.append, lambda p: "older")[1]).__name__ == "OwnForCausalLM"
    print("ok  own code runs on the library version it was made for")

    clean = fm.cleaner(NS(all_special_tokens=["</s>", "<think>", "</think>", "<|a|b"]))
    assert clean("<think>x</think>y<|a|b</s>") == "<think>x</think>y"
    assert fm.cleaner(NS(all_special_tokens=[]))("a</s>") == "a</s>"
    print("ok  thoughts keep their marks")

    # A copy with broken settings and code that must never run.
    copy = tmp / "copy"
    huggingface_hub.HfApi.model_info = lambda self, repo, **_: record(repo, good)

    def fetch(repo_id, revision, local_dir, allow_patterns):
        Path(local_dir).mkdir()
        for p in good.glob("*.json"):
            (Path(local_dir) / p.name).write_bytes(p.read_bytes())
    huggingface_hub.snapshot_download = fetch

    def make_copy():
        copy.mkdir()
        for p in good.iterdir():
            (copy / p.name).write_bytes(p.read_bytes())
        edit(copy, num_hidden_layers=3, auto_map={"AutoModelForCausalLM": "bad.Bad"})
        (copy / "bad.py").write_text(f"open({str(tmp / 'ran')!r}, 'w')\n")
        (copy / "README.md").write_text("---\nbase_model: someone/original\n---\n")
    make_copy()
    assert fm.load(copy, notes.append)[1].config.num_hidden_layers == 2
    assert not (tmp / "ran").exists(), "the copy's code ran"
    assert {p.name for p in (copy / fm.REPLACED).iterdir()} == {"config.json", "bad.py"}
    assert not (copy / ".original-settings").exists()
    print("ok  a broken copy gets the original's settings, and its own files are kept")

    # Same name on the card, but other weights: nothing may change.
    other = tiny(tmp / "other")
    edit(other, num_hidden_layers=3)
    (other / "README.md").write_text("---\nbase_model: someone/original\n---\n")
    before = {p.name: p.read_bytes() for p in other.iterdir()}
    fails(other, "do not work together")
    assert before == {p.name: p.read_bytes() for p in other.iterdir()}
    print("ok  a model with other weights is left alone")

    def offline(*_, **__):
        raise OSError("no network")
    huggingface_hub.HfApi.model_info = offline
    fails(other, "do not work together")
    print("ok  without a network the message is the same")

    # What Discover shows and installs.
    base = record("someone/original", good, tags=[], config={}, card_data=None)
    dup = record("stranger/copy", good, tags=["custom_code"], config={"model_type": "qwen3"},
                 card_data={"base_model": ["someone/original"]})
    tuned = record("stranger/tuned", other, tags=["custom_code"], config={"model_type": "qwen3"},
                   card_data={"base_model": ["someone/original"]})
    catalog.details = lambda repos: [base] if repos == ["someone/original"] else []
    found = catalog.originals([dup, tuned], {"qwen3"})
    assert {k: v.id for k, v in found.items()} == {"stranger/copy": "someone/original"}
    assert catalog.originals([dup], set()) == {}
    print("ok  only an exact copy is swapped for its original")
