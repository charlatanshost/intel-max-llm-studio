"""
Runs full-size models through vLLM, for several chats at once. Optional.

Why: Studio's own engine for full-size models (max_engine.py) answers one chat at a time. Measured on
Qwen3-8B on the Max 1100, 2027-01-01: one chat 39.9 tok/s there and 38.8 in vLLM, but eight chats
together 39.6 there and 294.7 in vLLM. vLLM takes about 90 s to load, against 16 s.

vLLM's authors test on other Intel cards, not on this one. So only models whose replies were compared
here are used with it automatically; others run in it only if the owner says so.

It runs in its authors' container (Podman, without root), because it needs newer Intel libraries than the
rest of Studio. The container has no network. It gets the Max card, the model's folder (read only) and a
folder for compiled code. Studio talks to it through a socket file.
"""

import http.client
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import max_card
import memory_plan
from gguf_engine import Refused, _message
from sandbox import _env, _quiet

ROOT = Path(__file__).resolve().parent.parent
# Version 0.36.0. setup.sh reads the name from this line.
IMAGE = "docker.io/vllm/vllm-openai-xpu@sha256:b62f1ac6def8c13f18e3f519e581946fe69b9c1c0aece2630fd5a38d05f1c44a"
NAME = "local-llm-vllm"             # only one runs at a time
CACHE = ROOT / "vllm-cache"         # compiled code. vLLM keeps it for each number of chats and context length
# Class of the model -> whether its replies were compared with Studio's own engine on the card.
# These all keep a plain cache of keys and values, whose size cache_per_token() knows.
MODELS = {"Qwen3ForCausalLM": True, "OuroForCausalLM": False, "Qwen2ForCausalLM": False,
          "LlamaForCausalLM": False, "MistralForCausalLM": False}
WORK = 3 * 1024 ** 3                # bytes on the card for its calculations
SMALLEST = 2048                     # tokens per chat
LOAD_LIMIT = 600                    # seconds
CLOSE_WAIT = 10                     # seconds to end by itself. While it loads it does not listen to the signal
MODES = ("auto", "studio", "vllm")
_problem = {"at": 0.0, "text": ""}


def _config(path: Path) -> dict:
    try:
        cfg = json.loads((path / "config.json").read_text())
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def support(path: Path) -> str | None:
    """"checked", "untested", or None for a model that vLLM is not offered for."""
    cfg = _config(path)
    kind = (cfg.get("architectures") or [None])[0]
    if path.suffix == ".gguf" or kind not in MODELS or cfg.get("quantization_config"):
        return None
    return "checked" if MODELS[kind] else "untested"


def problem(fresh: bool = False) -> str:
    """Why vLLM cannot run here, or nothing. Remembered for a minute, because the pages ask all the time."""
    if fresh or time.time() - _problem["at"] > 60:
        _problem.update(at=time.time(), text=_look())
    return _problem["text"]


def _look() -> str:
    if os.getuid() == 0:
        return "The server runs as root. Run it as a normal user."
    if not shutil.which("podman", path=_env()["PATH"]):
        return "Podman is not installed. Run ./setup.sh to add it."
    if not _quiet("podman", "image", "exists", IMAGE):
        return "vLLM is not downloaded yet. Run ./setup.sh to add it."
    return ""


def choose(mode: str, chats: int, path: Path) -> bool:
    """Whether to load this model in vLLM. Automatic: for several chats, if the model was checked."""
    if mode == "vllm":
        return True
    return mode != "studio" and chats > 1 and support(path) == "checked" and not problem(fresh=True)


def cache_per_token(cfg: dict) -> int:
    """Bytes of cache each token of a chat takes, in 16-bit numbers."""
    heads = cfg["num_attention_heads"]
    size = cfg.get("head_dim") or cfg["hidden_size"] // heads
    loops = cfg.get("total_ut_steps") or 1          # Ouro caches every loop
    return 2 * 2 * cfg["num_hidden_layers"] * loops * (cfg.get("num_key_value_heads") or heads) * size


def plan(cfg: dict, weights: int, free: int, chats: int) -> tuple[int, int]:
    """(tokens per chat, bytes of cache). The cache gets a fixed size: vLLM's own way is to fill a share
    of the card, and a full card can hang the driver."""
    if not free:
        raise memory_plan.DoesNotFit("The driver does not say how much of the card is free, so vLLM is not started.")
    room = free - memory_plan.CARD_RESERVE * 1024 ** 2 - WORK - weights
    each = cache_per_token(cfg)
    tokens = min(room // each // chats, cfg.get("max_position_embeddings") or 8192) // 1024 * 1024       # coarse: every other length is compiled anew
    if tokens < SMALLEST:
        raise memory_plan.DoesNotFit(f"This model does not fit on the card with {chats} chats at once in vLLM. Choose fewer chats.")
    # One block of 16 tokens more per chat, for a reply that ends inside a block.
    return tokens, (tokens + 16) * chats * each


def devices(card: Path | None) -> list[str]:
    """The card's two device files."""
    names = [p.name for p in (card / "device/drm").glob("*") if p.name.startswith(("card", "renderD"))] if card else []
    if len(names) != 2:
        raise RuntimeError("the Max card's device files were not found")
    return [f"/dev/dri/{n}" for n in sorted(names)]


def command(path: Path, name: str, box: str, cards: list[str], chats: int, tokens: int, cache: int) -> list[str]:
    return ["podman", "run", "--rm", "--replace", "--pull=never", f"--name={NAME}",
            "--cgroups=disabled",               # stays with the server, so it ends when the server does
            "--log-driver=none", "--network=none", "--no-hosts", "--http-proxy=false", "--hostname=vllm",
            "--read-only", "--cap-drop=all", "--security-opt=no-new-privileges",
            "--group-add=keep-groups", *[f"--device={c}" for c in cards],
            "--shm-size=8g", "--tmpfs=/tmp:rw,nosuid,nodev,size=2g",
            f"--volume={path}:/model:ro", f"--volume={box}:/talk", f"--volume={CACHE}:/cache",
            "--env=HOME=/cache", "--env=XDG_CACHE_HOME=/cache", "--env=VLLM_CACHE_ROOT=/cache/vllm",
            "--env=ONEAPI_DEVICE_SELECTOR=level_zero:gpu", "--env=HF_HUB_OFFLINE=1", "--env=VLLM_NO_USAGE_STATS=1",
            "--env=VLLM_HOST_IP=127.0.0.1", "--env=VLLM_WORKER_MULTIPROC_METHOD=spawn",
            "--entrypoint=vllm", IMAGE, "serve", "/model",
            "--uds=/talk/s", f"--served-model-name={name}", "--dtype=bfloat16", "--seed=0",
            f"--max-model-len={tokens}", f"--max-num-seqs={chats}", f"--kv-cache-memory-bytes={cache}",
            "--generation-config=vllm",         # the settings come from Studio, not from the model's folder
            "--no-enable-prefix-caching",       # not compared on this card yet
            "--disable-uvicorn-access-log"]


class _Connection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def translate(body: dict) -> dict:
    """llama-server's names for the settings, in vLLM's."""
    out = {k: v for k, v in body.items() if k not in ("reasoning_format", "return_progress", "cache_prompt", "repeat_penalty")}
    if "repeat_penalty" in body:
        out["repetition_penalty"] = body["repeat_penalty"]
    return {**out, "stream": True, "stream_options": {"include_usage": True}}


class VllmEngine:
    """One running vLLM server."""
    proc = None

    def __init__(self, path: Path, name: str, log_path: Path, chats: int = 1):
        if why := problem(fresh=True):
            raise RuntimeError(why)
        if not support(path):
            raise RuntimeError("vLLM is not offered for this kind of model")
        self.path, self.name, self.log_path, self.chats = path, name, log_path, max(1, chats)
        cfg = _config(path)
        self.arch = cfg.get("model_type")
        self.weights = sorted(path.glob("*.safetensors"))
        self.context, cache = plan(cfg, sum(p.stat().st_size for p in self.weights), max_card.memory_free(), self.chats)
        CACHE.mkdir(mode=0o700, exist_ok=True)
        # Only this account can open the folder, so only it can talk to the model.
        self.box = tempfile.mkdtemp(prefix="local-llm-vllm-", dir=_env()["XDG_RUNTIME_DIR"])
        try:
            with open(log_path, "w") as log:
                self.proc = subprocess.Popen(
                    command(path, name, self.box, devices(max_card.CARD), self.chats, self.context, cache),
                    env=_env(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            self._wait_ready()
            self._warm_up()
        except BaseException:
            self.close()
            raise

    def _ask(self, method: str, where: str, body: dict | None = None, timeout: float = 60) -> bytes:
        conn = _Connection(f"{self.box}/s", timeout)
        try:
            conn.request(method, where, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
            r = conn.getresponse()
            data = r.read()
        finally:
            conn.close()
        if r.status != 200:
            raise RuntimeError(_message(data))
        return data

    def _drop_file_cache(self) -> None:
        """The card has its own copy of the weights. See gguf_engine.Engine._drop_file_cache."""
        for p in self.weights:
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

    def _wait_ready(self) -> None:
        end = time.time() + LOAD_LIMIT
        while time.time() < end:
            self._drop_file_cache()
            if not self.alive():
                lines = [x for x in self.log_path.read_text(errors="replace").splitlines() if x.strip()]
                errors = [x for x in lines if "error" in x.lower()] or lines
                raise RuntimeError("vLLM stopped: " + " ".join(errors[-2:])[-300:])
            try:
                self._ask("GET", "/health", timeout=10)
                self._drop_file_cache()
                return
            except (OSError, RuntimeError, http.client.HTTPException):
                time.sleep(0.5)
        raise RuntimeError("vLLM did not become ready in time")

    def _warm_up(self) -> None:
        """Practice on a short and a long prompt, so that the first reply does not wait for the driver's compiler."""
        for prompt in ("Count to ten.", "One two three four five six seven. " * 90):
            for _ in self.chat({"messages": [{"role": "user", "content": prompt}], "max_tokens": 24, "temperature": 0}):
                pass

    def count(self, text: str) -> int:
        """Tokens in this text."""
        return json.loads(self._ask("POST", "/tokenize", {"model": self.name, "prompt": text, "add_special_tokens": False}))["count"]

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def chat(self, body: dict):
        """Yield ("text", piece) items, then one ("done", {...}), like gguf_engine.Engine. Closing the
        generator drops the connection, which makes vLLM stop."""
        conn, t0, first = _Connection(f"{self.box}/s", 600), time.time(), None
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps({**translate(body), "model": self.name}),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            if r.status != 200:
                raise (Refused if r.status == 400 else RuntimeError)(_message(r.read()))
            if self.arch == "ouro" and (body.get("chat_template_kwargs") or {}).get("enable_thinking"):
                yield "text", "<think>\n"       # its template puts the opening tag in the prompt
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
                for c in d.get("choices") or []:
                    if text := (c.get("delta") or {}).get("content"):
                        first = first or time.time()
                        yield "text", text
                    done["reason"] = c.get("finish_reason") or done["reason"]
                done["usage"] = d.get("usage") or done["usage"]
            if done["reason"] is None:
                raise RuntimeError("vLLM stopped before the reply finished")
            done["timings"]["prompt_ms"] = 1000 * ((first or time.time()) - t0)
            yield "done", done
        finally:
            conn.close()

    def close(self) -> None:
        if self.alive():
            self.proc.terminate()               # podman passes it on
            try:
                self.proc.wait(CLOSE_WAIT)
            except subprocess.TimeoutExpired:
                _quiet("podman", "rm", "--force", "--ignore", "--time=0", NAME, wait=30)
                self.proc.kill()
                self.proc.wait()
        shutil.rmtree(self.box, ignore_errors=True)
