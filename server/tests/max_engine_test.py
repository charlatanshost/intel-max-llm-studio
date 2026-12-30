"""Checks the full-size engine's loading and maths on the processor. Does not use the card.

    xpu-env/bin/python server/tests/max_engine_test.py
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["ONEAPI_DEVICE_SELECTOR"] = "opencl:cpu"     # hides the card
os.environ["ZE_AFFINITY_MASK"] = "99"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from tokenizers import Tokenizer, models  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

import max_engine as M  # noqa: E402

assert not torch.xpu.is_available(), "the card is visible"
assert torch.backends.mkldnn.deterministic
print("ok  repeatable maths is switched on")

M.DEVICE, M._FUSED = "cpu", M._PLAIN
torch.manual_seed(0)

M._Uploader.SIZE = 1000
up = M._Uploader()
assert not up.buffer.is_pinned()
for shapes in ([(7, 3)], [(1000,)], [(50, 41), (9, 41), (30, 41)], [(1001, 2)], [(0, 4), (3, 4)]):
    for kind in (torch.bfloat16, torch.float32):
        pieces = [torch.randn(s).to(kind) for s in shapes]
        assert torch.equal(up("w", *pieces), torch.cat(pieces).to(torch.bfloat16)), shapes
print("ok  weights arrive unchanged, whole or in parts")

plain, damage = M._Uploader._copy, []


def damaged(self, flat, to):
    total = plain(self, flat, to)
    if damage and damage.pop():
        to[5] = 3
    return total


M._Uploader._copy = damaged
w = torch.randn(40, 9).to(torch.bfloat16)
damage[:] = [True]
assert torch.equal(up("w", w), w), "a damaged copy was not repeated"
damage[:] = [True, True]
try:
    up("w", w)
    raise SystemExit("a weight damaged twice was accepted")
except RuntimeError as exc:
    assert "corrupted twice" in str(exc)
M._Uploader._copy = plain
print("ok  a damaged weight is sent again, and refused the second time")

with tempfile.TemporaryDirectory() as tmp:
    cfg = Qwen3Config(vocab_size=50, hidden_size=64, intermediate_size=96, num_hidden_layers=3, head_dim=128,
                      num_attention_heads=2, num_key_value_heads=1, eos_token_id=1, rope_theta=10000.0,
                      max_position_embeddings=512, tie_word_embeddings=False)
    ref = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
    ref.save_pretrained(tmp, max_shard_size="60KB")
    assert len(list(Path(tmp).glob("*.safetensors"))) > 1
    vocab = {f"t{i}": i for i in range(50)}
    PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, "t0")), eos_token="t1") \
        .save_pretrained(tmp)
    # The engine reads rope_theta where published models have it.
    import json
    f = Path(tmp) / "config.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "rope_theta": 10000.0}))
    e = M.MaxEngine(Path(tmp))
    sd = ref.state_dict()
    for i, (head, tail) in enumerate(e.W):
        p = f"model.layers.{i}."
        assert torch.equal(head[1], torch.cat([sd[p + f"self_attn.{n}_proj.weight"] for n in "qkv"]))
        assert torch.equal(tail[3], torch.cat([sd[p + f"mlp.{n}_proj.weight"] for n in ("gate", "up")]))
    ids = torch.randint(2, 50, (1, 20))
    with torch.inference_mode():
        want = ref(ids).logits[0, -1].float()
    got = torch.from_numpy(first := e._prefill(ids[0].tolist(), 0))
    assert (got - want).abs().max() < 0.05 * want.abs().max(), (got - want).abs().max()
    print("ok  the engine gives the same numbers as the library")

    # Scores handed out earlier must not change when the next ones arrive.
    kept = first.copy()
    with torch.inference_mode():
        want = ref(torch.cat([ids, torch.tensor([[7]])], 1)).logits[0, -1].float()
    second = torch.from_numpy(e._step(7, 20))
    assert (first == kept).all() and second.shape == (50,)
    assert (second - want).abs().max() < 0.05 * want.abs().max()
    ask = {"messages": [{"role": "user", "content": "x"}], "temperature": 0, "top_p": 1, "max_tokens": 9}
    e.tok.chat_template = "{% for m in messages %}t3 t4 t5{% endfor %}"
    e.tok.backend_tokenizer.pre_tokenizer = __import__("tokenizers").pre_tokenizers.Whitespace()
    replies = [list(e.chat({**ask, **more})) for more in ({}, {}, {"repeat_penalty": 1.3, "temperature": 0.8, "seed": 1})]
    drop = [[item for item in r if item[0] == "text"] for r in replies]
    assert drop[0] == drop[1] and all(r[-1][0] == "done" for r in replies)
    print("ok  word by word it still agrees, and whole replies work")
