"""
Full-precision (bf16) decode for Ouro and Qwen3 on the Intel Max 1100.

The stock Hugging Face loop launches so many tiny kernels per layer that the CPU,
not the card, sets the speed. This one keeps the maths and drops the overhead:
  * q/k/v and gate/up weights are concatenated, so each is a single launch
  * fused scaled_dot_product_attention over a preallocated KV cache
  * norms, rope and residuals fused by torch.compile, across the layer boundary

The models themselves are unchanged: original weights, every layer, and for Ouro
all of its loops, in order, for every token. The speed comes only from how the
work is handed to the card. Keep it that way; do not draft or exit early.
"""

import json
import os
import queue
import threading
import time
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_BACKEND", "intel")   # an NVIDIA card is also visible

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

DEVICE, DTYPE = "xpu", torch.bfloat16
# Without this, oneDNN may add numbers in a different order each time, and the same question can
# get another answer at temperature 0.
torch.backends.mkldnn.deterministic = True
MAX_CONTEXT = {"ouro": 16384, "qwen3": 40960}    # Ouro needs 1.6 MB of cache per token
GROW = 2048                                      # cache grows in steps of this many tokens
PREFILL_CHUNK = 1024


def supports(path: Path) -> bool:
    try:
        cfg = json.loads((path / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return cfg.get("model_type") in MAX_CONTEXT and not cfg.get("quantization_config") \
        and not cfg.get("rope_scaling") and not cfg.get("use_sliding_window")


def _norm(x, w):
    y = x.float()
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w


def _attn_in(x, n1, wqkv, qkn, cos, sin, heads, kv):
    t = x.shape[1]
    h = F.linear(_norm(x, n1), wqkv).view(1, t, heads + 2 * kv, 128).transpose(1, 2)
    qk = h[:, :heads + kv]
    if qkn is not None:
        qk = _norm(qk, qkn)
    qk = qk * cos + torch.cat((qk[..., 64:], qk[..., :64]), -1) * sin
    return qk[:, :heads], qk[:, heads:], h[:, heads + kv:]


def _attn_out(x, o, wo, n2, n3, wgu, wd, n4):
    a = F.linear(o.transpose(1, 2).reshape(1, x.shape[1], -1), wo)
    x = x + (a if n2 is None else _norm(a, n2))
    g, u = F.linear(_norm(x, n3), wgu).chunk(2, -1)
    m = F.linear(F.silu(g) * u, wd)
    return x + (m if n4 is None else _norm(m, n4))


def _between(x, o, wo, n2, n3, wgu, wd, n4, n1, wqkv, qkn, cos, sin, heads, kv):
    x = _attn_out(x, o, wo, n2, n3, wgu, wd, n4)
    return (x, *_attn_in(x, n1, wqkv, qkn, cos, sin, heads, kv))


_PLAIN = (_attn_in, _between, _attn_out)
_FUSED = tuple(torch.compile(f) for f in _PLAIN)


def _fixed(size: int, dtype):
    """Memory on the computer that stays in place, for everything sent to or from the card."""
    return torch.empty(size, dtype=dtype, pin_memory=DEVICE == "xpu")


class _Uploader:
    """Copies weights to the card through one buffer that stays in place, and proves they arrived.

    A plain copy hands the driver a new piece of ordinary memory for every weight, which is freed
    straight after. The computer froze twice with a PCIe error from the card while tests used this
    engine, and on 2026-12-27 a weight had reached the card damaged. Whether those copies are the
    cause is not known."""

    SIZE = 32 * 2 ** 20         # values, so 64 MB

    def __init__(self):
        self.buffer = _fixed(self.SIZE, DTYPE)
        self.arrived = _fixed(1, torch.int64)

    def _copy(self, flat, to) -> int:
        """Copy to the card and return the sum of the source's raw values."""
        total = 0
        for a in range(0, flat.numel(), self.SIZE):
            part = flat[a:a + self.SIZE].to(DTYPE)
            total += part.view(torch.int16).sum(dtype=torch.int64).item()
            staged = self.buffer[:part.numel()]
            staged.copy_(part)
            to[a:a + part.numel()].copy_(staged)       # waits, so the buffer is free again
        return total

    def __call__(self, name: str, *pieces):
        """Join the pieces along their first dimension, on the card."""
        shape = (sum(p.shape[0] for p in pieces), *pieces[0].shape[1:])
        for _ in range(2):
            t = torch.empty(shape, dtype=DTYPE, device=DEVICE)
            flat, at, want = t.view(-1), 0, 0
            for p in pieces:
                want += self._copy(p.reshape(-1), flat[at:at + p.numel()])
                at += p.numel()
            self.arrived.copy_(flat.view(torch.int16).sum(dtype=torch.int64))
            if self.arrived.item() == want:
                return t
        raise RuntimeError(f"{name} arrived on the GPU corrupted twice. The card is probably "
                           "in a bad state after a stall; reboot the machine.")


class MaxEngine:
    def __init__(self, path: Path):
        cfg = json.loads((path / "config.json").read_text())
        self.arch = cfg["model_type"]
        self.n_layers = cfg["num_hidden_layers"]
        self.loops = cfg.get("total_ut_steps", 1) if self.arch == "ouro" else 1
        self.heads, self.kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.context = min(MAX_CONTEXT[self.arch], cfg["max_position_embeddings"])
        # Only the tokenizer files are needed. Without this the library stops to ask about Ouro's code.
        self.tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=False)
        eos = cfg.get("eos_token_id")
        self.eos = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}
        try:
            eos = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
            self.eos |= set(eos if isinstance(eos, list) else [eos])
        except (OSError, ValueError, KeyError):
            pass
        self._load(path)

        inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, 128, 2).float() / 128))
        ang = torch.outer(torch.arange(self.context).float(), inv)
        self.cos = torch.cat([ang.cos()] * 2, -1).to(DEVICE, DTYPE)
        self.sin = torch.cat([-ang.sin(), ang.sin()], -1).to(DEVICE, DTYPE)

        self.scores = _fixed(self.head.shape[0], torch.float32)
        self.K: list = [None] * (self.n_layers * self.loops)
        self.V: list = [None] * (self.n_layers * self.loops)
        self.size = 0
        self.cached: list[int] = []     # tokens whose cache entries are valid
        self._warm()

    def _load(self, path: Path) -> None:
        files = sorted(path.glob("*.safetensors"))
        index = {}
        for f in files:
            h = safe_open(str(f), "pt", device="cpu")
            index.update({k: h for k in h.keys()})

        upload = _Uploader()

        def get(*names):
            return upload(names[0], *(index[n].get_tensor(n) for n in names))

        self.emb = get("model.embed_tokens.weight")
        self.head = get("lm_head.weight") if "lm_head.weight" in index else self.emb
        self.norm = get("model.norm.weight")
        self.W = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            a, m = p + "self_attn.", p + "mlp."
            qkn = None
            if self.arch == "qwen3":
                q, k = get(a + "q_norm.weight"), get(a + "k_norm.weight")
                qkn = torch.cat([q.expand(self.heads, 128), k.expand(self.kv, 128)])[:, None]
            ouro = self.arch == "ouro"
            self.W.append((
                (get(p + "input_layernorm.weight"),
                 get(a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"), qkn),
                (get(a + "o_proj.weight"),
                 get(p + "input_layernorm_2.weight") if ouro else None,
                 get(p + "post_attention_layernorm.weight"),
                 get(m + "gate_proj.weight", m + "up_proj.weight"),
                 get(m + "down_proj.weight"),
                 get(p + "post_attention_layernorm_2.weight") if ouro else None)))

    def _reserve(self, need: int) -> None:
        if need <= self.size:
            return
        size = min(self.context, (need + GROW - 1) // GROW * GROW)
        # One tensor at a time, handing freed blocks back as we go: they are too
        # small to be reused, and would otherwise pile up in torch's allocator.
        for store in (self.K, self.V):
            for j, old in enumerate(store):
                new = torch.zeros(1, self.kv, size, 128, device=DEVICE, dtype=DTYPE)
                if old is not None:
                    new[:, :, :self.size].copy_(old[:, :, :self.size])
                store[j] = new
                del old
                if j % 48 == 47:
                    torch.xpu.empty_cache()
        torch.xpu.empty_cache()
        self.size = size

    def _run(self, x, pos: int, fused: bool):
        """The whole model over x, which sits at positions pos.. onwards."""
        t = x.shape[1]
        end = pos + t
        cos, sin = self.cos[pos:end], self.sin[pos:end]
        causal = t > 1 and pos == 0
        mask = None
        if t > 1 and pos:
            mask = (torch.arange(end, device=DEVICE)[None]
                    <= torch.arange(pos, end, device=DEVICE)[:, None])[None, None]
        head_in, between, tail_out = _FUSED if fused else _PLAIN
        gqa = self.kv != self.heads
        for u in range(self.loops):
            q, k, v = head_in(x, *self.W[0][0], cos, sin, self.heads, self.kv)
            for i in range(self.n_layers):
                j = u * self.n_layers + i
                kk, vv = self.K[j], self.V[j]
                kk[:, :, pos:end].copy_(k)
                vv[:, :, pos:end].copy_(v)
                o = F.scaled_dot_product_attention(
                    q, kk[:, :, :end], vv[:, :, :end], attn_mask=mask,
                    is_causal=causal, enable_gqa=gqa)
                if i < self.n_layers - 1:
                    x, q, k, v = between(x, o, *self.W[i][1], *self.W[i + 1][0],
                                         cos, sin, self.heads, self.kv)
                else:
                    x = tail_out(x, o, *self.W[i][1])
            x = _norm(x, self.norm)
        return x

    def _fetch(self, x):
        """The scores of every possible next token after x, one position, as numpy."""
        self.scores.copy_(F.linear(x, self.head).view(-1).float())     # waits for the card
        return self.scores.numpy().copy()

    @torch.inference_mode()
    def _prefill(self, ids: list[int], pos: int):
        """Run ids from pos; return the last position's logits as numpy."""
        self._reserve(pos + len(ids))
        for a in range(0, len(ids), PREFILL_CHUNK):
            part = ids[a:a + PREFILL_CHUNK]
            x = F.embedding(torch.tensor([part], device=DEVICE), self.emb)
            x = self._run(x, pos + a, fused=False)
        return self._fetch(x[:, -1:])

    @torch.inference_mode()
    def _step(self, token: int, pos: int):
        """Run one token at pos; return the next token's logits as numpy."""
        self._reserve(pos + 1)
        x = F.embedding(torch.tensor([[token]], device=DEVICE), self.emb)
        x = self._run(x, pos, fused=True)
        return self._fetch(x)

    def _warm(self) -> None:
        self._prefill([1] * 32, 0)
        for i in range(8):
            self._step(1, 32 + i)

    def generate(self, prompt: list[int], limit: int, pick):
        """Yield tokens. pick(row, tokens_so_far) samples one from a logits row."""
        keep = 0
        for a, b in zip(self.cached, prompt[:-1]):      # reuse the shared start of the chat
            if a != b:
                break
            keep += 1
        self.cached = self.cached[:keep]
        row = self._prefill(prompt[keep:], keep)
        seq = list(prompt)
        self.cached = list(prompt)
        for made in range(1, limit + 1):
            token = pick(row, seq)
            seq.append(token)
            yield token
            if made == limit or token in self.eos or len(seq) > self.context:
                return
            row = self._step(token, len(seq) - 1)
            self.cached = list(seq)

    # The same interface as gguf_engine.Engine, so server.py treats them alike.
    def alive(self) -> bool:
        return True

    def close(self) -> None:
        self.W, self.K, self.V, self.cached, self.size = [], [], [], [], 0
        self.emb = self.head = self.norm = self.cos = self.sin = None

    def _text(self, tokens: list[int]) -> str:
        return self.tok.decode(tokens, clean_up_tokenization_spaces=False)

    def chat(self, body: dict):
        """Generate on a separate thread, so the card starts the next token while
        this one is still on its way to the browser. Closing stops the thread and
        waits for it, so the GPU is idle once this returns."""
        out, stop = queue.Queue(), threading.Event()

        def work():
            items = self._chat(body)
            try:
                for item in items:
                    out.put(item)
                    if stop.is_set():
                        break
            except Exception as exc:                             # noqa: BLE001
                out.put(("error", exc))
            finally:
                items.close()
                out.put(None)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        try:
            while (item := out.get()) is not None:
                if item[0] == "error":
                    raise item[1]
                yield item
        finally:
            stop.set()
            thread.join()

    def _chat(self, body: dict):
        t0 = time.time()
        kwargs = body.get("chat_template_kwargs") or {}
        text = self.tok.apply_chat_template(body["messages"], tokenize=False,
                                            add_generation_prompt=True, **kwargs)
        prompt = self.tok(text, add_special_tokens=False).input_ids
        room = self.context - len(prompt)
        if room < 1:
            raise RuntimeError(f"This chat is {len(prompt)} tokens long, over the "
                               f"{self.context} token limit. Start a new chat.")
        limit = min(body["max_tokens"], room)
        if text.rstrip().endswith("<think>"):
            yield "text", "<think>\n"      # opened by the template, so never generated

        out, sent, ttft, reason = [], 0, None, "length"
        for token in self.generate(prompt, limit, _sampler(body)):
            ttft = ttft or time.time() - t0
            if token in self.eos:
                reason = "stop"
                break
            out.append(token)
            piece = self._text(out[sent:])
            if piece.endswith("\ufffd") and len(out) - sent < 8:
                continue                   # part of a multi-token character
            sent = len(out)
            yield "text", piece
        if sent < len(out):
            yield "text", self._text(out[sent:])
        n = len(out) + (reason == "stop")
        yield "done", {"reason": reason, "timings": {"prompt_ms": (ttft or 0) * 1000},
                       "usage": {"prompt_tokens": len(prompt), "completion_tokens": n,
                                 "total_tokens": len(prompt) + n}}


def _sampler(body: dict):
    """Sampling on the CPU: full-vocabulary topk and multinomial are known to
    crash or hang on this card."""
    temp, top_p = body["temperature"], body["top_p"]
    top_k, penalty = body.get("top_k") or 0, body.get("repeat_penalty") or 1.0
    rng = np.random.default_rng(body.get("seed"))

    def pick(row, seq):
        if not np.isfinite(row).all():
            raise RuntimeError("The GPU returned invalid numbers. Eject and load the model "
                               "again; if it keeps happening, reboot the machine.")
        if penalty != 1.0:
            row = row.copy()
            seen = np.unique(seq)
            row[seen] = np.where(row[seen] > 0, row[seen] / penalty, row[seen] * penalty)
        if temp <= 0:
            return int(row.argmax())
        p = np.exp((row - row.max()) / temp)
        p /= p.sum()
        m = min(top_k or 1024, len(p))
        ids = np.argpartition(p, -m)[-m:]
        ids = ids[np.argsort(-p[ids])]
        q = p[ids]
        q = q[:int(np.searchsorted(np.cumsum(q / (q.sum() if top_k else 1.0)), top_p)) + 1]
        return int(rng.choice(ids[:len(q)], p=q / q.sum()))

    return pick
