"""
Runs GGUF models through llama.cpp's llama-server, as a child process bound to
localhost. server.py proxies chat requests to it.

Why: single-stream decode in PyTorch on the Max 1100 is limited by the CPU
launching many small kernels (about 38 of 40 ms per token). Measured on
Qwen3-8B on the Max, 2026-12-27: PyTorch 23 tok/s; llama.cpp Q4_K_M 73, Q8_0 58.

Ouro needs the local llama.cpp patch kept in ouro-llama.cpp.patch (24.8 tok/s at
Q8_0, against 5.8 in PyTorch).

Everything runs on the Max 1100 by the owner's choice. Do not route models to the
NVIDIA card in this machine, even though it is faster for a single chat.
"""

import http.client
import json
import math
import os
import re
import socket
import subprocess
import time
from pathlib import Path

import catalog
import gguf_file
import memory_plan
import pictures

ROOT = Path(__file__).resolve().parent.parent
GGUF_DIR = Path(os.environ.get("GGUF_DIR", ROOT / "gguf"))
# build-one: small-multiply kernel, combined loop controllers, layer mixing, short convolutions, expert sum and
# expert selection, faster single-token attention, a softmax fix, the experts' activation, long-chat flash attention, rotary
# position into the cache, repeatable oneDNN. build-situ is the same without the last two speedups.
# build-bias: all of the above, faster prompts and Inkling's position bias inside flash attention
# build-wide: all of the above, Inkling's controllers and convolutions combined for long passes, wide XMX launches
# build-check: all of the above, and speed switches that can change while a model is loaded
# Fallbacks, newest first: build-wide, build-bias, build-prompt (no position bias in flash attention), build-conv (results vary slightly per run), build-mix (no convolutions), build-dev (no layer
# mixing), build-next (small-multiply kernel only), build-sycl (none of them)
# build-experts: gate, up and activation of the chosen experts in one job, and no 64-bit divisions in hot kernels
# build-q8: the same, 16 threads for long 8-bit rows, and the memory planner (llama-fit-params)
# build-narrow: the same, and prompts read many tokens at a time through weights with short rows
SYCL_BIN = ROOT / "llama.cpp/build-tile/bin/llama-server"
SETVARS = "/opt/intel/oneapi/setvars.sh"
# Ouro caches every loop separately, about 1.6 MB per token of context, so its
# full 65536 would need over 100 GB. This cap takes about 26 GB.
CONTEXT_CAP = {"ouro": 16384}
# Tokens of a long prompt read in one step, where it is not llama.cpp's 512. Every step can read nearly all
# experts' weights again, so these read faster with fewer steps. A step needs working memory on the card, and
# one that is too large has hung the driver: only add a model after measuring it. The first that fits is used.
# The fast expert multiply takes 64 tokens per expert on average: Inkling's 128 experts end at 1,024.
# Qwen3 has no experts and gains about 5%, all of it at 1,024.
READ_STEP = {"qwen4exp": (2048, 1024), "inkling2_loop": (1024,), "qwen3": (1024,)}


# Draft models: gguf/draft/<model name>.<type>.gguf is used with every model file whose
# name starts with <model name>, e.g. Qwen3-8B.dflash2.gguf with Qwen3-8B-Q4_K_M.gguf.
# <type> is llama-server's --spec-type without "draft-". The draft model guesses a block of
# tokens and the full model checks them in one pass, so the full model still decides every token.
DRAFT_TOKENS = 4
# Per draft model: most guesses per pass, and the confidence below which it stops guessing.
# Inkling's passes over several tokens cost more, so it only drafts when the guesses look good.
DRAFT_SETTINGS = {"inkling-2-mini": (7, 0.7)}


def drafter(model: Path) -> tuple[Path, str] | None:
    """The draft model for this model and its type, or None."""
    name, best = SPLIT.sub("", model.stem).lower(), None
    for p in sorted((GGUF_DIR / "draft").glob("*.*.gguf")):
        target, kind = p.name[:-len(".gguf")].rsplit(".", 1)
        target = target.lower()
        if (name == target or name.startswith(target + "-")) and \
                (best is None or len(target) > best[0]):
            best = (len(target), p, "draft-" + kind.lower())
    return best[1:] if best else None


# The part that lets a model see pictures is a file of its own, the same for every version of the
# model: gguf/vision/Qwen4-35B-A3B.gguf goes with Qwen4-35B-A3B-UD-Q4_K_M.gguf.
# Next to its own size it needs working memory on the card. This is an estimate in MiB.
VISION_WORK = 1536


def vision_file(model: str) -> Path:
    """Where the vision part of a model file is, or would be."""
    return GGUF_DIR / "vision" / (catalog.LABEL.sub("", SPLIT.sub("", Path(model).stem)) + ".gguf")


def vision(model: Path) -> Path | None:
    p = vision_file(model.name)
    return p if p.is_file() else None


def discover() -> dict[str, Path]:
    if not GGUF_DIR.is_dir():
        return {}
    found = {}
    for p in sorted(GGUF_DIR.glob("*.gguf")):
        split = SPLIT.search(p.stem)
        if not split:
            found[p.stem.lower()] = p
        elif int(split[1]) == 1 and all(x.exists() for x in parts(p)):
            found[SPLIT.sub("", p.stem).lower()] = p
    return found


# A large model can be split into name-00001-of-00003.gguf and so on. llama.cpp is given
# the first file and finds the rest next to it.
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$")


def parts(path: Path) -> list[Path]:
    """Every file of this model, first to last."""
    split = SPLIT.search(path.stem)
    if not split:
        return [path]
    base = SPLIT.sub("", path.stem)
    return [path.with_name(f"{base}-{i:05d}-of-{split[2]}.gguf") for i in range(1, int(split[2]) + 1)]


_info_cache: dict[tuple, dict] = {}


def describe(path: Path) -> dict:
    """Facts from the GGUF header. Cached: the vocabulary has to be skipped
    entry by entry, and /stats asks every few seconds."""
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _info_cache:
        try:
            meta, used = {}, set()
            for p in parts(path):
                with open(p, "rb") as f:
                    facts, more = gguf_file.read(f)
                meta, used = meta or facts, used | more
        except Exception:                                        # noqa: BLE001
            pass                            # what was read so far still counts
        odd = gguf_file.unknown(used)
        arch = meta.get("general.architecture")
        _info_cache[key] = {
            "arch": arch,
            "context": meta.get(f"{arch}.context_length"),
            "layers": meta.get(f"{arch}.block_count"),
            "custom_code": False,
            "problem": f"{gguf_file.problem(path.name, odd)}. Look for another version of this model" if odd else None,
            "can_toggle_thinking": any(
                k in str(meta.get("tokenizer.chat_template", ""))
                for k in ("enable_thinking", "reasoning_effort")),
            "can_use_tools": "tools" in str(meta.get("tokenizer.chat_template", "")),
        }
    return dict(_info_cache[key])


class _InklingThoughts:
    """Inkling marks its thinking with its own tokens. Turn those into the
    <think> tags every other model uses."""
    START, END = "<|content_thinking|>", "<|end_message|>"
    OTHER = ("<|message_model|>", "<|content_text|>")

    def __init__(self):
        self.held = ""
        self.thinking = False

    def feed(self, text: str, last: bool = False) -> str:
        self.held += text
        out = ""
        while self.held:
            at = self.held.find("<|")
            if at < 0:
                # A tag may be split across pieces; hold back a trailing "<".
                keep = 1 if self.held.endswith("<") and not last else 0
                out += self.held[:len(self.held) - keep]
                self.held = self.held[len(self.held) - keep:]
                break
            out, self.held = out + self.held[:at], self.held[at:]
            tag = next((t for t in (self.START, self.END, *self.OTHER)
                        if self.held.startswith(t)), None)
            if tag is None:
                if not last and any(t.startswith(self.held)
                                    for t in (self.START, self.END, *self.OTHER)):
                    break
                out, self.held = out + "<|", self.held[2:]
                continue
            self.held = self.held[len(tag):]
            if tag == self.START and not self.thinking:
                out, self.thinking = out + "<think>\n", True
            elif tag == self.END and self.thinking:
                out, self.thinking = out + "\n</think>\n\n", False
        return out


class Engine:
    """One running llama-server."""

    def __init__(self, path: Path, log_path: Path, switches: dict | None = None,
                 context: int | None = None, system_gb: int = 0, chats: int = 1):
        self.path = path
        # Speed settings found by speedcheck.py. The engine reads this file while it runs.
        self.switches = dict(switches or {})
        self.control = log_path.with_suffix(".control")
        self.steps_file = log_path.with_suffix(".control.steps")
        self.set_switches(self.switches)
        self.log_path = log_path
        self.chats = max(1, chats)              # answered at once
        facts = describe(path)
        self.arch = facts["arch"]
        if facts["problem"]:
            raise RuntimeError(facts["problem"])
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

        # -ngl counts Ouro as 192 layers (48 x 4 loops). Anything lower leaves its
        # shared weights in system memory and runs the matmuls on the CPU.
        # --fit-target keeps 4 GB of the card free: asking for more than it has can hang
        # the driver for minutes.
        # Without -c, llama-server shrinks the context to fit the card.
        args = ["-m", str(path), "--host", "127.0.0.1", "--port", str(self.port),
                "-np", str(self.chats), "--reasoning-format", "none",
                "--fit-target", str(memory_plan.CARD_RESERVE)]
        env = dict(os.environ)
        env["ZES_ENABLE_SYSMAN"] = "1"          # lets it read free GPU memory
        env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu")   # server.py names one of several
        # Several chats fill the passes by themselves, and draft models are only tested with one.
        # Nor are they tested with a model that sees.
        self.vision = vision(path)
        self.draft = drafter(path) if self.chats == 1 and not self.vision else None
        for_vision = self.vision.stat().st_size // 1024 ** 2 + VISION_WORK if self.vision else 0
        self.system_bytes = 0                   # model data in system memory because the card is full
        placed = None
        planner, free = SYCL_BIN.with_name("llama-fit-params"), memory_plan.card_free()
        if planner.exists() and free:
            run = memory_plan.runner(planner, path, SETVARS, env)
            facts_for_plan = dict(
                arch=self.arch, trained=facts["context"] or 0,
                draft_mb=self.draft[0].stat().st_size // 1024 ** 2 if self.draft else 0,
                context=context, system_gb=system_gb, free_mb=free - for_vision,
                available=memory_plan.ram_available(), chats=self.chats)
            found = memory_plan.plan(run, **facts_for_plan)
            for step in READ_STEP.get(self.arch, ()):
                longer = memory_plan.longer_step(run, step, found, **facts_for_plan)
                if longer:
                    found = longer
                    args += ["-ub", str(step)]
                    # Wider multiplies than this leave the matrix units' fast path. The default on this card is 512.
                    env.setdefault("GGML_SYCL_XMX_MAX_COLS", str(step))
                    break
            placed, self.system_bytes = found["args"], found["system"]
            if not found["draft"]:
                self.draft = None
        elif context or system_gb or self.chats > 1:
            raise RuntimeError("the memory planner is missing or the driver does not say how much of the card "
                               "is free. Run setup.sh again, or set the context to Automatic, the system "
                               "memory to 0 and the chats at once to 1")
        args += placed or ["-ngl", "999"]
        if self.chats > 1:
            # One cache for all chats, which the fast attention steps need. A full cache would end every
            # chat, so each may use an equal share. Idle chats stay on the card.
            share = int(placed[placed.index("-c") + 1]) // self.chats
            args += ["--kv-unified", "--kv-unified-per-slot", str(share), "--no-cache-idle-slots"]
        if self.vision:
            args += ["--mmproj", str(self.vision)]
        if self.system_bytes:
            # Read into memory of its own: mapped files would be dropped and read from disk again.
            args += ["--load-mode", "none"]
        if self.draft:
            tokens, confidence = DRAFT_SETTINGS.get(
                self.draft[0].name.rsplit(".", 2)[0].lower(), (DRAFT_TOKENS, 0.0))
            args += ["--spec-type", self.draft[1], "-md", str(self.draft[0]), "-ngld", "999",
                     "--spec-draft-n-max", str(tokens), "--spec-draft-p-min", str(confidence)]
        if self.arch in CONTEXT_CAP and not placed:
            args += ["-c", str(CONTEXT_CAP[self.arch])]
        # Multiplies all experts of a pass in one launch on the matrix units, in bf16.
        # llama.cpp's default here (F32) runs them one at a time.
        env.setdefault("GGML_SYCL_DYNAMIC_PRECISION", "BF16")
        env["GGML_SYCL_CONTROL"] = str(self.control)
        cmd = ["bash", "-c", f'source {SETVARS} >/dev/null 2>&1; exec "$0" "$@"',
               str(SYCL_BIN), *args]
        with open(log_path, "w") as log:
            self.proc = subprocess.Popen(cmd, env=env, stdout=log,
                                         stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL)
        try:
            self._wait_ready()
            self.context = self._get("/props")["default_generation_settings"]["n_ctx"]
            self._warm_up()
        except BaseException:
            self.close()
            raise

    def _warm_up(self) -> None:
        """Practice on a short and a long prompt. The driver compiles the GPU code when it is
        first needed: over 30 s on a new machine or engine build, about a second per load later.
        Here that happens while the app shows the model as loading, not in the first reply."""
        prompts = ["Count to ten.", "One two three four five six seven. " * 90]
        if self.vision:
            prompts.append([{"type": "image_url", "image_url": {"url": pictures.plain_png(640, 480)}},
                            {"type": "text", "text": "What is this?"}])
        for prompt in prompts:
            try:
                for _ in self.chat({"messages": [{"role": "user", "content": prompt}],
                                    "max_tokens": 24, "temperature": 0, "cache_prompt": False}):
                    pass
            except (OSError, RuntimeError, http.client.HTTPException) as exc:
                if not self.alive():
                    raise RuntimeError("llama-server stopped during its first prompt") from exc
                return      # a model that cannot chat this way may still work otherwise

    def set_switches(self, switches: dict, profile: bool = False) -> None:
        """Change speed settings from the next pass on. Anything not named is at its default."""
        lines = [f"{k} {v}" for k, v in switches.items()] + (["PROFILE 1"] if profile else [])
        tmp = self.control.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, self.control)

    def complete(self, prompt: str, tokens: int, probs: int = 0, cache: bool = False) -> dict:
        """Continue a text without a chat template, for measuring. Always the likeliest word."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            conn.request("POST", "/completion", json.dumps({
                "prompt": prompt, "n_predict": tokens, "temperature": 0, "ignore_eos": True,
                "cache_prompt": cache, "n_probs": probs}), {"Content-Type": "application/json"})
            r = conn.getresponse()
            body = r.read()
        finally:
            conn.close()
        if r.status != 200:
            raise RuntimeError(_message(body))
        d = json.loads(body)
        words = [{"id": w["id"], "p": {t["id"]: math.exp(t["logprob"]) for t in w["top_logprobs"]}}
                 for w in d.get("completion_probabilities") or []]
        return {"text": d["content"], "words": words, "reply": d["timings"]["predicted_per_second"],
                "prompt": d["timings"]["prompt_per_second"]}

    def count(self, text: str) -> int:
        """Tokens in this text."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            conn.request("POST", "/tokenize", json.dumps({"content": text}), {"Content-Type": "application/json"})
            r = conn.getresponse()
            body = r.read()
        finally:
            conn.close()
        if r.status != 200:
            raise RuntimeError(_message(body))
        return len(json.loads(body)["tokens"])

    def alive(self) -> bool:
        return self.proc.poll() is None

    def _get(self, path: str) -> dict:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", path)
            r = conn.getresponse()
            body = r.read()
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}")
            return json.loads(body)
        finally:
            conn.close()

    def _drop_file_cache(self) -> None:
        """Drop the model file from system RAM; the card has its own copy. Left alone,
        a 28 GB model fills RAM, and on 2026-12-27 the kernel (6.8.0-146, the newest
        that supports this card) crashed while reclaiming it. --load-mode dio does not
        help: it cannot read into the SYCL upload buffers and falls back."""
        for path in [*parts(self.path), *([self.vision] if self.vision else [])]:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

    def _wait_ready(self, limit: int = 300) -> None:
        end = time.time() + limit
        dropped = 0.0
        while time.time() < end:
            if time.time() - dropped > 1:
                self._drop_file_cache()
                dropped = time.time()
            if not self.alive():
                lines = self.log_path.read_text(errors="replace").splitlines()
                errors = [x for x in lines if "error" in x.lower()] or lines
                raise RuntimeError("llama-server exited: " + " ".join(errors[-2:])[:300])
            try:
                self._get("/health")
                self._drop_file_cache()
                return
            except (OSError, RuntimeError, http.client.HTTPException):
                time.sleep(0.25)
        raise RuntimeError("llama-server did not become ready in time")

    def chat(self, body: dict):
        """Yield ("text", piece) items, then one ("done", {...}). With return_progress in the
        body, also ("progress", {...}) while the prompt is read. With a reasoning_format, thoughts
        and tool calls come as ("delta", {...}) in OpenAI's form instead of inside the text. Closing the
        generator drops the connection, which makes llama-server stop."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        split = "reasoning_format" in body
        inkling = (self.arch or "").startswith("inkling")
        tags = _InklingThoughts() if inkling and not split else None
        if inkling:
            # Inkling has effort levels rather than an on/off switch.
            kwargs = dict(body.get("chat_template_kwargs") or {})
            if kwargs.pop("enable_thinking", None) is False:
                kwargs["reasoning_effort"] = "none"
            body = {**body, "chat_template_kwargs": kwargs}
        try:
            conn.request("POST", "/v1/chat/completions",
                         json.dumps({**body, "stream": True,
                                     "stream_options": {"include_usage": True}}),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            if r.status != 200:
                why = _message(r.read())
                raise (Refused if r.status == 400 or "schema" in why else RuntimeError)(why)
            if self.arch == "ouro" and not split and \
                    (body.get("chat_template_kwargs") or {}).get("enable_thinking"):
                yield "text", "<think>\n"   # its template puts the opening tag in the prompt
            done = {"reason": None, "usage": {}, "timings": {}}
            for raw in r:
                if not raw.startswith(b"data: "):
                    continue
                data = raw[6:].strip()
                if data == b"[DONE]":
                    break
                d = json.loads(data)
                if d.get("error"):
                    raise RuntimeError(_message(data))
                if d.get("prompt_progress"):
                    yield "progress", d["prompt_progress"]
                for c in d.get("choices") or []:
                    delta = c.get("delta", {})
                    if extra := {k: delta[k] for k in ("reasoning_content", "tool_calls") if delta.get(k)}:
                        yield "delta", extra
                    text = delta.get("content")
                    if text and tags:
                        text = tags.feed(text)
                    if text:
                        yield "text", text
                    done["reason"] = c.get("finish_reason") or done["reason"]
                done["usage"] = d.get("usage") or done["usage"]
                done["timings"] = d.get("timings") or done["timings"]
            if done["reason"] is None:
                raise RuntimeError("llama-server stopped before the reply finished")
            if tags and (text := tags.feed("", last=True)):
                yield "text", text
            yield "done", done
        finally:
            conn.close()

    def close(self) -> None:
        if self.alive():
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


class Refused(RuntimeError):
    """The request itself is wrong, for example a schema the engine cannot use."""


def _message(body: bytes) -> str:
    try:
        return str(json.loads(body)["error"]["message"])
    except Exception:                                            # noqa: BLE001
        return body[:300].decode("utf-8", "replace")
