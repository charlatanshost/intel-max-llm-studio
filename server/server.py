"""
OpenAI-compatible server running local models on the Intel Data Center GPU Max 1100.

Why PyTorch rather than OpenVINO: OpenVINO's GPU plugin does not support Ponte
Vecchio (Max series). On this box it silently enumerated the NVIDIA card instead
and ran there through generic OpenCL at ~4 tok/s. PyTorch's native XPU backend
does target the Max 1100, so everything here runs on the intended GPU.

Two XPU-specific requirements, learned from the MythOuro project:
  * attn_implementation="eager" — Intel's SDPA kernel segfaults inside HF models
  * pad_token_id backfill      — some configs (e.g. OuroConfig) omit it

Three ways to run a model, all on the Max 1100:
  * gguf_engine.py  compressed GGUF models, through llama.cpp
  * older_engine.py models that bring code written for transformers 4, in a process of its own
  * max_engine.py   full-size Ouro and Qwen3, in PyTorch with far fewer launches
  * transformers    everything else

One model is resident at a time. Loading warms the kernels up front, because the
first generation after a load is otherwise ~20x slower while XPU JITs them.
"""

import atexit
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import unquote, urlsplit

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from http.cookies import CookieError, SimpleCookie
from starlette.datastructures import Headers
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from pydantic import BaseModel, Field, StrictBool, model_validator

import access
import attachments
import card_test
import catalog as hub
import chats
import documents
import downloads
import full_models
import gguf_engine
import gguf_file
import memory_plan
import turns
import vllm_engine
import older_engine
import pictures
import max_card
import max_engine
import meaning
import own_tools
import report
import speedcheck
import swarm
import sandbox
import swarm_files
import web
from transformers import (
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

DEVICE = "xpu"


def _uuid_at(i: int) -> str:
    """The unique ID of the device the selector level_zero:<i> names, or nothing."""
    import subprocess
    try:
        return subprocess.run(
            [sys.executable, "-c", "import torch; print(torch.xpu.get_device_properties(0).uuid)"],
            env={**os.environ, "ONEAPI_DEVICE_SELECTOR": f"level_zero:{i}"},
            capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _pick_card() -> None:
    """Run everything on one Max card. With more than one Intel GPU, this starts the server again
    with only the chosen one visible."""
    try:
        devices = [torch.xpu.get_device_properties(i) for i in range(torch.xpu.device_count())]
    except Exception as exc:                                     # noqa: BLE001
        print(f"[xpu] could not list the Intel GPUs: {exc}", flush=True)
        return
    if not devices:
        return
    chosen = devices[max_card.choose(devices)]
    # A selector from outside is the owner's own choice.
    if __name__ == "__main__" and "ONEAPI_DEVICE_SELECTOR" not in os.environ and \
            (len(devices) > 1 or max_card.intel_gpus() > 1):
        # PyTorch leaves out built-in graphics, so its numbers can differ from the selector's.
        number = max_card.selector(str(chosen.uuid), _uuid_at)
        if number is not None:
            print(f"[xpu] several Intel devices, using {number}: {chosen.name}", flush=True)
            os.environ["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{number}"
            os.execv(sys.executable, [sys.executable, *sys.argv])
        print("[xpu] several Intel devices, and the Max card could not be singled out", flush=True)
    max_card.use(chosen)


_pick_card()
ENGINES = (gguf_engine.Engine, max_engine.MaxEngine, older_engine.OlderEngine, vllm_engine.VllmEngine)     # same interface


def _models_dir() -> Path:
    """
    Where installed models live.

    MODELS_DIR wins when set; otherwise take the first path that exists, so the
    server works both before and after the move to the shared /srv location.
    """
    env = os.environ.get("MODELS_DIR")
    if env:
        return Path(env)
    for p in (Path("/srv/local-llm/models"),
              Path.home() / "models-pytorch"):
        if p.is_dir():
            return p
    return Path("/srv/local-llm/models")


MODELS_DIR = _models_dir()

app = FastAPI()


def _listen_address() -> str:
    """Who can connect. There is no login, so only this computer unless the owner chose
    otherwise: HOST, or the file listen-address next to this one. 0.0.0.0 is everyone."""
    try:
        saved = (Path(__file__).parent / "listen-address").read_text().strip()
    except OSError:
        saved = ""
    return os.environ.get("HOST") or saved or "127.0.0.1"


HOST = _listen_address()
LOCAL_NAMES = {"localhost", "127.0.0.1", "::1"}


class SameSiteOnly:
    """Refuse commands sent by other websites through the owner's browser, which could
    otherwise install and run a model. Programs send no Origin and are not affected."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and (problem := self._problem(scope)):
            return await JSONResponse({"ok": False, "error": problem}, 403)(scope, receive, send)
        await self.app(scope, receive, send)

    @staticmethod
    def _problem(scope) -> str | None:
        headers = Headers(scope=scope)
        host, origin = headers.get("host", ""), headers.get("origin")
        try:
            name, sender = urlsplit("//" + host).hostname, urlsplit(origin or "").netloc
        except ValueError:
            return "Bad request"
        if HOST in LOCAL_NAMES and name not in LOCAL_NAMES:
            return "This server only accepts local connections"
        if origin and scope["method"] != "GET" and sender != host:
            return "Requests from other websites are not accepted"
        return None


class PasswordGate:
    """While the password is on, everything but the login needs it. This computer itself only if the owner chose that."""

    # What the desktop icon and the card logger on this computer read. Neither says what is in a chat.
    HARMLESS = {"/health", "/admin/events"}

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            return              # the server has no websockets
        headers, client = Headers(scope=scope), (scope.get("client") or ("",))[0]
        scope["at_computer"] = access.local(client, headers)
        try:
            token = SimpleCookie(headers.get("cookie", "")).get(access.COOKIE)
        except CookieError:
            token = None
        scope["login"] = token.value if token else ""
        here = scope["at_computer"]
        if access.needed(here) and scope["path"] != "/login" and not (here and scope["method"] == "GET" and scope["path"] in self.HARMLESS):
            problem, status = "Log in first, or send the password as API key", 401
            ok = access.logged_in(scope["login"])
            kind, _, key = headers.get("authorization", "").partition(" ")
            if not ok and kind.lower() == "bearer" and key:
                try:
                    ok = await run_in_threadpool(access.right, key.strip(), access.sender(client))
                    problem = "Wrong password"
                except access.Refused as exc:
                    problem, status = str(exc), 429
            if not ok:
                if scope["method"] == "GET" and "text/html" in headers.get("accept", ""):
                    answer = HTMLResponse(access.PAGE, 401)
                else:
                    answer = JSONResponse({"ok": False, "detail": problem, "error": {"message": problem, "code": status, "type": "authentication_error"}}, status)
                answer.headers["Cache-Control"] = "no-store"
                return await answer(scope, receive, send)
            scope["login_ok"] = True
        await self.app(scope, receive, send)


app.add_middleware(PasswordGate)
app.add_middleware(SameSiteOnly)            # the last one added looks first

_loaded: dict[str, tuple] = {}      # name -> (tokenizer, model)
_load_lock = threading.Lock()
_turns = turns.Turns()
_recent = deque(maxlen=20)          # recent generation metrics
_started_at = time.time()
_loading: dict = {}                 # {name, phase, started} while a load runs
_events = deque(maxlen=300)         # activity log for the Developer tab

INCOMPLETE = downloads.NOTE
REPO_RE = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")


def log(kind: str, text: str) -> None:
    """Record an event for the Developer tab. Never pass prompt or reply text:
    the endpoint that serves these has no authentication."""
    _events.append({"at": time.time(), "kind": kind, "text": text})
    print(f"[{kind}] {text}", flush=True)


_downloads = downloads.Downloads(log)
documents.helper = meaning.Helper(Path(__file__).parent / "meaning.log", log, keep=lambda: bool(_loaded),
                                  blocked=lambda: _card_tester.running)
_card_tester = card_test.Tester(max_card.counters, log)

# Applied when a chat request leaves them unset.
DEFAULTS = {"temperature": 0.7, "top_p": 0.9, "max_tokens": 1024}


def discover() -> dict[str, Path]:
    """Every directory under MODELS_DIR holding a config.json is a model, and so
    is every .gguf file in the GGUF directory."""
    found = gguf_engine.discover()
    if MODELS_DIR.is_dir():
        for d in sorted(MODELS_DIR.iterdir()):
            if d.is_dir() and (d / "config.json").exists() \
                    and not (d / INCOMPLETE).exists():
                found[d.name.lower()] = d
    return found


def describe(path: Path) -> dict:
    """Facts about an installed model, read from its own config files."""
    if path.suffix == ".gguf":
        return {**gguf_engine.describe(path), "engine": "llama.cpp", "can_see": bool(gguf_engine.vision(path))}

    def read(name):
        try:
            return json.loads((path / name).read_text())
        except (OSError, ValueError):
            return {}

    cfg, tok = read("config.json"), read("tokenizer_config.json")
    text = cfg.get("text_config") or cfg
    template = tok.get("chat_template") or ""
    if not isinstance(template, str):
        template = json.dumps(template)
    jinja = path / "chat_template.jinja"
    if jinja.exists():
        template += jinja.read_text(errors="ignore")
    context, tuned = text.get("max_position_embeddings"), max_engine.supports(path)
    if tuned:
        context = min(context, max_engine.MAX_CONTEXT[cfg["model_type"]])
    return {
        "arch": cfg.get("model_type"),
        "context": context,
        "layers": text.get("num_hidden_layers"),
        "engine": "max" if tuned else "pytorch",
        "vllm": vllm_engine.support(path),
        "custom_code": bool(cfg.get("auto_map")),
        "can_toggle_thinking": "enable_thinking" in template,
    }


def dir_size(path: Path) -> int:
    if path.is_file():
        return sum(p.stat().st_size for p in gguf_engine.parts(path))
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


# uvicorn re-raises SIGTERM once it has shut down, which skips atexit; the
# shutdown event covers that case and atexit covers the rest.
@app.on_event("shutdown")
@atexit.register
def _stop_engines() -> None:
    for entry in list(_loaded.values()):
        if isinstance(entry, ENGINES):
            entry.close()
    documents.helper.stop()


_mem_cache = {"at": 0.0, "used": 0}


def _engine_memory() -> tuple[int, int]:
    """(used, total) bytes on the card while llama-server runs. It is another
    process, so torch's own counters do not see it."""
    if time.time() - _mem_cache["at"] > 5:
        _mem_cache.update(at=time.time(),
                          used=int((_xpu_smi()["mem_used_mb"] or 0) * 1048576))
    return _mem_cache["used"], torch.xpu.get_device_properties(0).total_memory


# ---------- speed check ----------
_checking: dict = {}                # {name, done, total} while a speed check runs
_last_chat = 0.0
_check_lock = threading.Lock()
QUIET = 5                           # seconds without a chat before the check goes on


def _chats_here() -> int:
    """Chats running or waiting for the model."""
    return sum(_turns.counts().values())


@contextmanager
def _chat_turn(engine=None):
    """Holds a place at the model for one chat. The speed check stays out of the way meanwhile."""
    global _last_chat
    try:
        with _turns.chat(getattr(engine, "chats", 1), engine):
            yield
    finally:
        _last_chat = time.time()


def start_speed_check(name: str, engine, path: Path) -> bool:
    """Check this model in the background. False if one is running already."""
    with _check_lock:
        if _checking:
            return False
        _checking.update(name=name, done=0, total=1)

    @contextmanager
    def turn():
        while True:
            while _chats_here() or time.time() - _last_chat < QUIET:
                if _loaded.get(name) is not engine:
                    raise speedcheck.Interrupted("unloaded")
                time.sleep(0.2)
            with _turns.alone():
                if _loaded.get(name) is not engine:
                    raise speedcheck.Interrupted("unloaded")
                if not _chats_here():
                    yield
                    return

    def work():
        t0 = time.time()
        try:
            result = speedcheck.check(
                engine, turn, lambda done, total: _checking.update(done=done, total=total))
            speedcheck.save(path, gguf_engine.SYCL_BIN, result)
            engine.switches = result["switches"]
            engine.set_switches(engine.switches)
            log("speed", f"{name}: replies {result['reply']} tok/s, prompts {result['prompt']} tok/s, "
                         f"checked in {time.time() - t0:.0f}s")
        except speedcheck.Interrupted as exc:
            if _loaded.get(name) is engine and not engine.alive():
                # Saved, so that it is not tried again at every load.
                speedcheck.save(path, gguf_engine.SYCL_BIN, {
                    "at": time.time(), "switches": {}, "error": "The engine stopped during the check."})
                log("error", f"{name}: the engine stopped during the speed check")
            else:
                log("speed", f"{name}: speed check not finished: {exc}")
        except Exception as exc:                                 # noqa: BLE001
            log("error", f"{name}: speed check failed: {exc}")
        finally:
            _checking.clear()

    threading.Thread(target=work, daemon=True).start()
    return True


def _unload_locked(name: str) -> None:
    if name in _loaded:
        entry = _loaded.pop(name)
        if isinstance(entry, ENGINES):
            entry.close()
        del entry
        torch.xpu.empty_cache()
        log("model", f"unloaded {name}")


def _load_locked(name: str, path: Path, **choice):
    """Load a model next to those that are loaded already. Caller holds _load_lock."""
    t_load = time.time()
    _loading.update(name=name, phase="weights", started=t_load)
    try:
        _loaded[name] = _load(name, str(path), **choice)
    except Exception as exc:
        torch.xpu.empty_cache()
        log("error", f"loading {name} failed: {exc}")
        raise HTTPException(status_code=500, detail=f"could not load {name}: {exc}") from exc
    finally:
        _loading.clear()
    log("model", f"loaded {name} in {time.time() - t_load:.0f}s")
    return _loaded[name]


def _not_testing() -> None:
    if _card_tester.running:
        raise HTTPException(status_code=409, detail="The card is being tested. Wait until the test on the Card page is done, or stop it there")


def get_models(wanted: dict[str, int]) -> dict:
    """Load several GGUF models side by side. `wanted` has how many chats each has to answer at once;
    a context or a smaller number chosen on the Models page is used instead."""
    if len(wanted) == 1:
        name = next(iter(wanted))
        return {name: get_model(name)}

    def ready():
        got = {n: _loaded.get(n) for n in wanted}
        return got if all(isinstance(e, gguf_engine.Engine) and e.alive() for e in got.values()) else None

    if got := ready():
        return got
    _not_testing()
    with _turns.alone(), _load_lock:
        if got := ready():
            return got
        _not_testing()
        models, memory = discover(), memory_plan.settings()
        # A model loaded alone may have taken all of the card for its context, so start again.
        for other in list(_loaded):
            _unload_locked(other)
        try:
            for i, name in enumerate(sorted(wanted, key=lambda n: -dir_size(models[n]))):
                need = next(c for c in memory_plan.CHATS if c >= min(wanted[name], 8))
                chats = min(memory["chats"].get(name, need), need)      # places nobody uses would cost memory
                _load_locked(name, models[name], chats=chats, log_name=f"llama-server{f'-{i + 1}' if i else ''}.log",
                             context=memory["context"].get(name) or (8192 * chats if chats > 1 else 16384))
        except HTTPException as exc:
            for name in wanted:
                _unload_locked(name)
            raise HTTPException(status_code=500, detail=f"{exc.detail.rstrip('.')}. The swarm needs {' and '.join(sorted(wanted))} on "
                                "the card together. Choose a smaller model for some roles, or set a shorter context or fewer "
                                "chats at once under Models.") from exc
        return {n: _loaded[n] for n in wanted}


def get_model(name: str):
    """Load `name` alone (this unloads others), or use it if it is loaded."""
    def current():
        entry = _loaded.get(name)
        # A llama-server that died is started again rather than reused.
        if isinstance(entry, (gguf_engine.Engine, older_engine.OlderEngine, vllm_engine.VllmEngine)) and not entry.alive():
            return None
        return entry

    if (entry := current()) is not None:
        return entry

    _not_testing()
    with _load_lock:
        if (entry := current()) is not None:
            return entry
        _not_testing()

        models = discover()
        if name not in models:
            raise HTTPException(status_code=404, detail=f"unknown model {name!r}")
        for other in list(_loaded):
            _unload_locked(other)
        entry = _load_locked(name, models[name])
        # Not with part of the model in system memory: the CPU's share would hide the differences.
        if isinstance(entry, gguf_engine.Engine) and os.environ.get("SPEED_CHECK") != "0" \
                and not entry.system_bytes \
                and not speedcheck.saved(models[name], gguf_engine.SYCL_BIN):
            start_speed_check(name, entry, models[name])
        return entry


def _load(name: str, path: str, chats: int | None = None, context: int | None = None,
          log_name: str = "llama-server.log"):
    """Read, place and warm one model. Caller holds _load_lock."""
    # It starts again in the memory that is always left free, so it takes nothing from this model's context.
    documents.helper.stop()
    if path.endswith(".gguf"):
        found = speedcheck.saved(Path(path), gguf_engine.SYCL_BIN) or {}
        memory = memory_plan.settings()
        # With MGLRU on, this kernel crashed while a large model was loading. Using system
        # memory makes that more likely, so it is left out until MGLRU is off.
        system_gb = 0 if _mglru() else memory["system_gb"]
        try:
            engine = gguf_engine.Engine(
                Path(path), Path(__file__).parent / log_name, found.get("switches"),
                context or memory["context"].get(name), system_gb, chats or memory["chats"].get(name, 1))
        except memory_plan.DoesNotFit as exc:
            if memory["system_gb"] and not system_gb:
                raise RuntimeError(f"{exc} System memory is not used while the Linux setting MGLRU is on: "
                                   "it crashed this kind of computer. To turn it off until the next restart, "
                                   "run: echo n | sudo tee /sys/kernel/mm/lru_gen/enabled") from exc
            raise
        if engine.system_bytes:
            log("model", f"{name}: {engine.system_bytes / 2 ** 30:.1f} GB in system memory, replies will be slower")
        return engine

    memory = memory_plan.settings()
    wanted = chats or memory["chats"].get(name, 1)
    if vllm_engine.choose(memory["engine"].get(name, "auto"), wanted, Path(path)):
        log("model", f"{name}: starting vLLM for {wanted} chat{'s' * (wanted > 1)} at once")
        return vllm_engine.VllmEngine(Path(path), name, Path(__file__).parent / "vllm.log", wanted)

    if max_engine.supports(Path(path)):
        return max_engine.MaxEngine(Path(path))

    found = full_models.load(
        Path(path), lambda text: log("model", text),
        lambda p: older_engine.OlderEngine(p, Path(__file__).parent / "older-engine.log"))
    if isinstance(found, older_engine.OlderEngine):
        return found
    tok, model = found
    try:
        model = model.to(DEVICE).eval()
    except torch.OutOfMemoryError as exc:
        raise full_models.CannotLoad("It is too large for the free memory on the card. "
                                     "Look for a GGUF version, which is smaller.") from exc

    _loading["phase"] = "warmup"
    t0 = time.time()
    full_models.first_words(tok, model, DEVICE)
    print(f"[xpu] warmed {name} in {time.time() - t0:.0f}s", flush=True)

    return tok, model


class Message(BaseModel):
    role: str
    # OpenAI clients also send a list of parts, or nothing next to tool calls.
    content: str | list[dict] | None = ""
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    reasoning_content: str | None = None

    @property
    def pictures(self) -> int:
        return sum(p.get("type") == "image_url" for p in self.content) if isinstance(self.content, list) else 0

    def plain(self) -> dict:
        text = self.content or ""
        if isinstance(text, list):
            if other := {str(p.get("type")) for p in text} - {"text", "image_url"}:
                raise HTTPException(status_code=400, detail=f"Only text and pictures can be sent, not {', '.join(sorted(other))}")
            if self.pictures:
                try:
                    text = [pictures.part(p) if p["type"] == "image_url" else {"type": "text", "text": str(p.get("text") or "")}
                            for p in text]
                except pictures.Unusable as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
            else:
                text = "\n".join(str(p.get("text") or "") for p in text)
        more = {k: v for k in ("tool_calls", "tool_call_id", "name", "reasoning_content") if (v := getattr(self, k))}
        return {"role": "system" if self.role == "developer" else self.role, "content": text, **more}


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    # None means "use the configured default" rather than a hardcoded value.
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False
    top_k: int | None = None
    repetition_penalty: float | None = None
    seed: int | None = None
    # Only templates that know the switch (Qwen3 and similar) react to it.
    enable_thinking: bool | None = None
    # Adds chunks that say how much of the prompt has been read.
    progress: bool = False
    # The rest only works with GGUF models.
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None
    parallel_tool_calls: bool | None = None
    response_format: dict | None = None
    stop: str | list[str] | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    # Studio's own: let the model search the web and read pages. web_links are addresses from earlier in the chat.
    web: StrictBool = False
    web_links: list[str] = Field(default=[], max_length=1000)
    # Answer from this folder of documents, see documents.py.
    documents: str = ""
    # Let the model use these of the user's own tool servers, see own_tools.py.
    own_tools: list[str] = Field(default=[], max_length=own_tools.MOST_SERVERS)

    @model_validator(mode="before")
    @classmethod
    def _newer_name(cls, data):
        if isinstance(data, dict) and data.get("max_tokens") is None and data.get("max_completion_tokens"):
            data = {**data, "max_tokens": data["max_completion_tokens"]}
        return data

    @property
    def structured(self) -> bool:
        return bool(self.tools) or (self.response_format or {}).get("type", "text") != "text"


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {"id": n, "object": "model", "created": int(time.time()),
             "owned_by": "intel-max-1100"}
            for n in discover()
        ],
    }


# ---------- who can use this server ----------
@app.post("/login")
async def login(request: Request):
    client = access.sender(request.client.host if request.client else "")
    try:
        password = json.loads(await _body(request, 4096))["password"]
        ok = access.exists() and isinstance(password, str) and await run_in_threadpool(access.right, password, client)
    except (ValueError, KeyError, TypeError):
        ok = False
    except access.Refused as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, 429)
    if not ok:
        log("access", f"wrong password from {client}")
        return JSONResponse({"ok": False, "error": "That password is not right"}, 401)
    log("access", f"login from {client}")
    return await run_in_threadpool(_with_login, {"ok": True}, request)


def _with_login(data: dict, request: Request) -> JSONResponse:
    answer = JSONResponse(data)
    https = "https" in (request.url.scheme, request.headers.get("x-forwarded-proto"))
    answer.set_cookie(access.COOKIE, access.new_login(), max_age=access.DAYS * 86400, httponly=True, samesite="strict", secure=https)
    return answer


@app.post("/logout")
def logout(request: Request):
    access.log_out(request.scope.get("login", ""))
    answer = JSONResponse({"ok": True})
    answer.delete_cookie(access.COOKIE)
    return answer


def _saved_address() -> str:
    try:
        return (Path(__file__).parent / "listen-address").read_text().strip() or "127.0.0.1"
    except OSError:
        return "127.0.0.1"


@app.get("/access")
def access_state(request: Request):
    return {"ok": True, "password": access.exists(), "on": access.needed(), "here": access.here(),
            "logged_in": access.logged_in(request.scope.get("login", "")), "open": HOST not in LOCAL_NAMES,
            "open_next": (os.environ.get("HOST") or _saved_address()) not in LOCAL_NAMES,
            "at_computer": request.scope["at_computer"], "port": request.scope["server"][1],
            "addresses": [f"http://{a}:{request.scope['server'][1]}" for a in _addresses()]}


def _addresses() -> list[str]:
    """This computer's addresses on its networks."""
    try:
        rows = json.loads(_run(["ip", "-j", "-4", "addr", "show", "up", "scope", "global"]) or "[]")
        return [a["local"] for r in rows for a in r.get("addr_info", []) if not r["ifname"].startswith(("docker", "podman", "veth", "br-", "virbr"))]
    except (ValueError, KeyError, TypeError):
        return []


class Access(BaseModel):
    password: str | None = None
    reset: StrictBool = False
    on: StrictBool | None = None
    here: StrictBool | None = None      # ask on this computer too
    open: StrictBool | None = None


class WebChoice(BaseModel):
    service: str
    address: str = ""


@app.get("/web")
def web_state(request: Request):
    return {"ok": True, **web.settings(), "at_computer": request.scope["at_computer"]}


@app.post("/web")
def change_web(choice: WebChoice, request: Request):
    if not request.scope["at_computer"]:
        raise HTTPException(status_code=403, detail="This can only be changed on the computer itself")
    try:
        web.choose(choice.service, choice.address)
    except web.Failed as exc:
        why = str(exc)
        return {"ok": False, "error": why[:1].upper() + why[1:]}
    log("web", f"web search is now {choice.service}")
    return web_state(request)


@app.post("/access")
def change_access(change: Access, request: Request):
    """Set the password, turn it on or off, reset it (there is none then), choose whether this computer is
    asked too, or whether other devices can connect after the next restart."""
    if not request.scope["at_computer"]:
        raise HTTPException(status_code=403, detail="This can only be changed on the computer itself")
    try:
        if change.password is not None:
            access.set_password(change.password, change.here)
            log("access", "a new password was set")
        elif change.reset or change.on is False:
            if HOST not in LOCAL_NAMES or _saved_address() not in LOCAL_NAMES:
                raise access.Refused("Other devices can connect, so the password stays on. Close Studio to them and restart it first")
            access.remove() if change.reset else access.choose(on=False)
            log("access", "the password was reset" if change.reset else "the password was turned off")
        elif change.on or change.here is not None:
            access.choose(change.on, change.here)
            log("access", "the password was turned on" if change.on else f"this computer is {'also' if change.here else 'not'} asked for the password")
        elif change.open is not None:
            if change.open and not access.needed():
                raise access.Refused("Set a password and turn it on first")
            (Path(__file__).parent / "listen-address").write_text("0.0.0.0\n" if change.open else "127.0.0.1\n")
            log("access", f"after a restart, other devices {'can' if change.open else 'cannot'} connect")
    except access.Refused as exc:
        return {"ok": False, "error": str(exc)}
    state = access_state(request)
    if access.needed(True) and not state["logged_in"]:      # whoever just chose this is not locked out by it
        return _with_login({**state, "logged_in": True}, request)
    return state


# ---------- saved chats and attached files ----------
async def _body(request: Request, largest: int) -> bytes:
    data = bytearray()
    async for part in request.stream():
        data += part
        if len(data) > largest:
            raise HTTPException(status_code=413, detail=f"Larger than {largest // 1024 ** 2} MB")
    return bytes(data)


def _chat_owner(request: Request) -> None:
    if request.scope.get("login_ok") or request.scope.get("at_computer"):
        return
    if not chats.allowed("", request.url.hostname or "", request.headers.get("x-chat-code", "")):
        raise HTTPException(status_code=403, detail="The chat code is needed on this device")


@app.get("/chats")
def chat_list(request: Request):
    _chat_owner(request)
    # The code is only of use when other devices can reach this server.
    return {"ok": True, "chats": chats.listing(), "code": None if HOST in LOCAL_NAMES or access.needed() else chats.code()}


@app.post("/chats/search")          # POST, so that the words do not end up in the server's log
async def chat_search(request: Request):
    _chat_owner(request)
    try:
        text = json.loads(await _body(request, 1024 ** 2))["text"]
        if not isinstance(text, str):
            raise ValueError("not text")
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=400, detail="Send the words to look for as text") from exc
    return {"ok": True, "chats": await run_in_threadpool(chats.search, text[:500])}


@app.get("/chats/{chat}")
def chat_load(chat: str, request: Request):
    _chat_owner(request)
    try:
        found = chats.load(chat)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="This chat could not be read") from exc
    if found is None:
        raise HTTPException(status_code=404, detail="This chat was deleted")
    return found


@app.put("/chats/{chat}")
async def chat_save(chat: str, rev: int, request: Request):
    _chat_owner(request)
    data = await _body(request, chats.LARGEST)
    try:
        body = json.loads(data)
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            raise ValueError("not a chat")
        return {"ok": True, "rev": await run_in_threadpool(chats.save, chat, body, rev)}
    except chats.Conflict:
        raise HTTPException(status_code=409, detail="This chat was changed somewhere else") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="This is not a chat") from exc


@app.delete("/chats/{chat}")
def chat_delete(chat: str, request: Request):
    _chat_owner(request)
    try:
        chats.delete(chat)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="This is not a chat") from exc
    return {"ok": True}


# ---------- saved swarm runs ----------
@app.get("/swarm/runs")
def run_list(request: Request):
    _chat_owner(request)
    return {"ok": True, "runs": chats.listing(chats.RUNS)}


@app.get("/swarm/runs/{run}")
def run_load(run: str, request: Request):
    _chat_owner(request)
    try:
        found = chats.load(run, chats.RUNS)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="This run could not be read") from exc
    if found is None:
        raise HTTPException(status_code=404, detail="This run was deleted")
    return found


@app.put("/swarm/runs/{run}")
async def run_save(run: str, request: Request):
    """A run is saved once, when it ends, and does not change after that."""
    _chat_owner(request)
    data = await _body(request, chats.LARGEST)
    try:
        body = json.loads(data)
        if not isinstance(body, dict) or not isinstance(body.get("tasks"), list) or not isinstance(body.get("agents"), dict):
            raise ValueError("not a run")
        await run_in_threadpool(chats.save, run, body, 0, chats.RUNS)
    except chats.Conflict:
        raise HTTPException(status_code=409, detail="This run is saved already") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="This is not a swarm run") from exc
    return {"ok": True}


@app.delete("/swarm/runs/{run}")
def run_delete(run: str, request: Request):
    _chat_owner(request)
    try:
        chats.delete(run, chats.RUNS)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="This is not a swarm run") from exc
    return {"ok": True}


_reading = threading.Semaphore(2)


@app.post("/attach")
async def attach(name: str, request: Request):
    """The text of a file and how many tokens it takes. The file itself is not kept."""
    data = await _body(request, attachments.LARGEST)

    def work():
        with _reading:
            text = attachments.text_of(name[-200:], data)
        engine = next((e for e in list(_loaded.values()) if isinstance(e, gguf_engine.Engine)), None)
        try:
            return text, engine.count(text), True
        except Exception:                                        # noqa: BLE001
            return text, len(text) // 4, False      # no model loaded: a rough guess
    try:
        text, tokens, exact = await run_in_threadpool(work)
    except attachments.Unreadable as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "text": text, "tokens": tokens, "exact": exact}


# ---------- folders of documents ----------
def _documents(f, *args):
    try:
        return f(*args)
    except documents.Unknown:
        raise HTTPException(status_code=404, detail="This folder of documents was deleted") from None
    except documents.Failed as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_preparing = {"thread": None, "error": "", "download": None}
_prepare_lock = threading.Lock()


def _prepare_documents() -> None:
    """Make every folder searchable by meaning, in the background and only while no chat, load or speed check needs the card."""
    def work():
        t0, done = time.time(), 0
        try:
            while True:
                left = [f["id"] for f in documents.listing() if f["ready"] < f["parts"]]
                if not left:
                    with _prepare_lock:         # nothing can be added between this look and the end
                        if not any(f["ready"] < f["parts"] for f in documents.listing()):
                            _preparing["thread"] = None
                            break
                    continue
                for folder in left:
                    while True:
                        while _chats_here() or _loading or _checking or time.time() - _last_chat < QUIET:
                            time.sleep(0.2)
                        with _turns.alone(), _load_lock:
                            try:
                                n = documents.prepare(folder)
                            except documents.Unknown:
                                break           # deleted meanwhile
                        done += n
                        if not n:
                            break
            if done:
                log("documents", f"{done} passages can now be found by meaning, in {time.time() - t0:.0f}s")
        except Exception as exc:                                 # noqa: BLE001
            _preparing.update(thread=None, error=str(exc)[:200])
            log("error", f"documents are searched by words only: {exc}")

    if not meaning.installed():
        return
    with _prepare_lock:
        if not _preparing["thread"]:
            _preparing.update(error="", thread=threading.Thread(target=work, daemon=True))
            _preparing["thread"].start()


@app.get("/documents")
def document_folders(request: Request):
    _chat_owner(request)
    return {"ok": True, "folders": documents.listing(),
            "meaning": {"installed": meaning.installed(), "size": meaning.SIZE, "working": bool(_preparing["thread"]),
                        "error": _preparing["error"], "download": _preparing["download"]}}


@app.post("/documents/meaning")
def install_meaning(request: Request):
    """Download the small model that finds passages by meaning, or try again after an error."""
    _chat_owner(request)

    def work():
        try:
            meaning.fetch(lambda done: _preparing.update(download=done))
            log("download", "the model for searching documents by meaning is ready")
        except Exception as exc:                                 # noqa: BLE001
            _preparing.update(error=f"The download failed: {exc}"[:200])
            log("error", f"downloading the model for searching by meaning failed: {exc}")
        finally:
            _preparing.update(download=None)
        _prepare_documents()

    if meaning.installed():
        _prepare_documents()
        return {"ok": True}
    with _prepare_lock:
        if _preparing["download"] is None:
            _preparing.update(download=0, error="")
            threading.Thread(target=work, daemon=True).start()
    return {"ok": True}


class NewFolder(BaseModel):
    name: str


@app.post("/documents")
def new_document_folder(new: NewFolder, request: Request):
    _chat_owner(request)
    return _documents(documents.create, new.name)


@app.get("/documents/{folder}")
def document_files(folder: str, request: Request):
    _chat_owner(request)
    return {**_documents(documents.about, folder), "list": _documents(documents.files, folder)}


@app.delete("/documents/{folder}")
def delete_documents(folder: str, request: Request):
    _chat_owner(request)
    _documents(documents.delete, folder)
    return {"ok": True}


class Names(BaseModel):
    names: list[str] = Field(max_length=documents.MOST_FILES)


@app.post("/documents/{folder}/remove")
def remove_documents(folder: str, gone: Names, request: Request):
    _chat_owner(request)
    _documents(documents.remove, folder, gone.names)
    return _documents(documents.about, folder)


@app.put("/documents/{folder}")
async def add_document(folder: str, request: Request):
    """One file. Its name comes in a header, so that it does not end up in the server's log."""
    _chat_owner(request)
    try:
        about = json.loads(unquote(request.headers["x-file"]))
        name, size, changed = str(about["name"])[-400:], int(about["size"]), int(about["changed"])
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail="The name of the file is missing") from exc
    data = await _body(request, attachments.LARGEST)

    def work():
        with _reading:
            try:
                text, error = attachments.text_of(name.rsplit("/", 1)[-1], data), ""
            except attachments.Unreadable as exc:
                text, error = "", str(exc)
        _documents(documents.add, folder, name, size, changed, text, error)
        if not _preparing["error"]:             # after an error the page offers to try again
            _prepare_documents()
        return {"ok": True, "error": error}
    return await run_in_threadpool(work)


@app.get("/health")
def health():
    return {"status": True, "loaded": sorted(_loaded), "available": sorted(discover())}


def _mglru() -> bool:
    """Whether the kernel's newer memory reclaim is on. With it, kernel 6.8.0-146 crashed
    while a model near half the size of the RAM was loading."""
    try:
        return int(Path("/sys/kernel/mm/lru_gen/enabled").read_text(), 16) != 0
    except (OSError, ValueError):
        return False


@app.get("/stats")
def stats():
    """Everything the manager page displays: GPU, models, throughput."""
    models = discover()
    memory = memory_plan.settings()
    try:
        props = torch.xpu.get_device_properties(0)
        total = props.total_memory
        device_name = props.name
    except Exception:                                            # noqa: BLE001
        total, device_name = 0, "unknown"

    try:
        allocated = torch.xpu.memory_allocated(0)
        reserved = torch.xpu.memory_reserved(0)
    except Exception:                                            # noqa: BLE001
        allocated = reserved = 0

    engine = next((e for e in list(_loaded.values())
                   if isinstance(e, (gguf_engine.Engine, vllm_engine.VllmEngine))), None)
    if engine:
        allocated, total = _engine_memory()
        reserved = allocated

    rates = [r["tok_s"] for r in _recent if r.get("tok_s")]
    return {
        "device": device_name,
        "memory": {
            "allocated": allocated,
            "reserved": reserved,
            "total": total,
            "percent": round(100 * reserved / total, 1) if total else 0,
        },
        "loaded": sorted(_loaded),
        "loading": ({"name": _loading.get("name"), "phase": _loading.get("phase"),
                     "elapsed": round(time.time() - _loading.get("started", time.time()), 1)}
                    if _loading else None),
        "checking": dict(_checking) or None,
        "chats": {**_turns.counts(),
                  "limit": max((getattr(e, "chats", 1) for e in list(_loaded.values())), default=1)},
        "uptime_seconds": int(time.time() - _started_at),
        "throughput": {
            "last": _recent[-1] if _recent else None,
            "average": round(sum(rates) / len(rates), 1) if rates else None,
            "best": round(max(rates), 1) if rates else None,
            "samples": len(rates),
        },
        "recent": list(_recent),
        "models": [
            {
                "name": n,
                "size": dir_size(p),
                "loaded": n in _loaded,
                "path": str(p),
                **describe(p),
                "speed": speedcheck.saved(p, gguf_engine.SYCL_BIN) if p.suffix == ".gguf" else None,
                "context_choice": memory["context"].get(n),
                "chats_choice": memory["chats"].get(n, 1),
                "engine_choice": memory["engine"].get(n, "auto"),
                "max_context": describe(p).get("context"),
                # A loaded GGUF reports the context that actually fitted.
                **({"context": e.context, "device": max_card.NAME, "system_bytes": e.system_bytes, "chats": e.chats,
                    "can_see": bool(e.vision)}
                   if isinstance(e := _loaded.get(n), gguf_engine.Engine) else {}),
                **({"context": e.context, "chats": e.chats, "in_vllm": True} if isinstance(e, vllm_engine.VllmEngine) else {}),
            }
            for n, p in models.items()
        ],
        "ram": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        "mglru": _mglru(),
        "vllm_problem": vllm_engine.problem(),
        "system_gb": memory["system_gb"],
        "system_gb_max": memory_plan.largest_limit(),
        "disk_free": shutil.disk_usage(MODELS_DIR).free if MODELS_DIR.exists() else 0,
    }


def _run(cmd: list[str], timeout: int = 5) -> str:
    import subprocess
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout).stdout
    except Exception:                                            # noqa: BLE001
        return ""


_smi_card = None


def _smi_id() -> str:
    global _smi_card
    if _smi_card is None:
        _smi_card = max_card.smi_id(_run(["xpu-smi", "discovery"]))
    return _smi_card


def _xpu_smi() -> dict:
    """Power/frequency/memory from xpu-smi. Utilisation and temperature read
    N/A on this card under the stock driver, so they are reported as None."""
    out = _run(["xpu-smi", "stats", "-d", _smi_id()])
    fields = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split("|") if p.strip()]
        if len(parts) == 2:
            fields[parts[0]] = parts[1]

    def num(key):
        v = fields.get(key, "N/A")
        try:
            return float(v)
        except ValueError:
            return None

    return {
        "power_w": num("GPU Power (W)"),
        "freq_mhz": num("GPU Frequency (MHz)"),
        "temp_c": num("GPU Core Temperature (C)"),
        "util_percent": num("GPU Utilization (%)"),
        "mem_used_mb": num("GPU Memory Used (MiB)"),
        "mem_util_percent": num("GPU Memory Util (%)"),
    }


_temp_cache = {"at": 0.0, "core": None, "mem": None}


def _xpu_temps() -> dict:
    """
    Core and memory temperature of the Max card.

    xpu-smi only reports these as root — as a normal user both read N/A, which
    is why `stats` and an unprivileged `dump` look like the card has no sensor.
    A pinned NOPASSWD sudoers rule (see deploy/README.md)
    allows exactly this one read-only argument vector and nothing else.

    Cached briefly: each call spawns xpu-smi, and the page polls every 3s.
    """
    now = time.time()
    if now - _temp_cache["at"] < 4:
        return {"core": _temp_cache["core"], "mem": _temp_cache["mem"]}

    out = _run(["sudo", "-n", "/usr/bin/xpu-smi", "dump",
                "-d", _smi_id(), "-m", "3,4", "-n", "1"], timeout=8)

    core = mem = None
    for line in out.strip().splitlines():
        if "Timestamp" in line or not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            def n(v):
                try:
                    return round(float(v), 1)
                except ValueError:
                    return None
            core, mem = n(parts[2]), n(parts[3])

    _temp_cache.update(at=now, core=core, mem=mem)
    return {"core": core, "mem": mem}


def _nvidia_smi() -> list[dict]:
    out = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ])
    gpus = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 6:
            continue

        def n(v):
            try:
                return float(v)
            except ValueError:
                return None

        gpus.append({
            "vendor": "NVIDIA", "name": f[0],
            "mem_used_mb": n(f[1]), "mem_total_mb": n(f[2]),
            "util_percent": n(f[3]), "temp_c": n(f[4]), "power_w": n(f[5]),
        })
    return gpus


def _hwmon_temps() -> dict:
    """
    Temperatures from sysfs hwmon.

    Note on the Max 1100: the i915 hwmon nodes on this card expose energy and
    power but *no* temp*_input at all, and xpu-smi reports N/A for both core and
    memory temperature (its `health` output omits the temperature sections
    entirely). So there is no GPU temperature to read here — only the CPU
    package/cores (coretemp), the NVMe drives, and wifi.
    """
    out = {"cpu_package": None, "cpu_max_core": None, "nvme": None, "gpu": None}
    cores = []
    for name_file in Path("/sys/class/hwmon").glob("hwmon*/name"):
        try:
            kind = name_file.read_text().strip()
            d = name_file.parent
        except OSError:
            continue

        for t in sorted(d.glob("temp*_input")):
            try:
                val = int(t.read_text().strip()) / 1000.0
            except (OSError, ValueError):
                continue
            label_file = Path(str(t).replace("_input", "_label"))
            label = label_file.read_text().strip() if label_file.exists() else ""

            if kind == "coretemp":
                if label.startswith("Package"):
                    out["cpu_package"] = round(val, 1)
                elif label.startswith("Core"):
                    cores.append(val)
            elif kind == "nvme" and label == "Composite" and out["nvme"] is None:
                out["nvme"] = round(val, 1)
            elif kind.startswith(("i915", "xe")):
                out["gpu"] = round(val, 1)

    if cores:
        out["cpu_max_core"] = round(max(cores), 1)
    return out


def _cpu() -> dict:
    model, cores = "unknown", os.cpu_count() or 0
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except Exception:                                            # noqa: BLE001
        pass

    def sample():
        parts = Path("/proc/stat").read_text().split("\n")[0].split()[1:]
        vals = [float(x) for x in parts[:8]]
        return sum(vals), vals[3]        # total, idle

    usage = None
    try:
        t1, i1 = sample()
        time.sleep(0.12)
        t2, i2 = sample()
        dt, di = t2 - t1, i2 - i1
        if dt > 0:
            usage = round(100 * (1 - di / dt), 1)
    except Exception:                                            # noqa: BLE001
        pass

    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            mem[k] = int(v.strip().split()[0]) * 1024
    except Exception:                                            # noqa: BLE001
        pass

    total = mem.get("MemTotal", 0)
    avail = mem.get("MemAvailable", 0)
    try:
        load = os.getloadavg()
    except OSError:
        load = (0, 0, 0)

    temps = _hwmon_temps()
    return {
        "model": model, "cores": cores, "usage_percent": usage,
        "load": [round(x, 2) for x in load],
        "ram_used": total - avail, "ram_total": total,
        "ram_percent": round(100 * (total - avail) / total, 1) if total else 0,
        "temp_package": temps["cpu_package"],
        "temp_max_core": temps["cpu_max_core"],
        "temp_nvme": temps["nvme"],
    }


@app.get("/card")
def card(request: Request):
    """Live readings from the Max. Cheap enough to poll every few seconds."""
    d = max_card.read(_xpu_temps) or {}
    if not request.scope["at_computer"]:
        for p in d.get("programs") or []:
            p["user"] = None                # names of accounts stay on this computer
    return {**d, "cpu": _cpu()}


@app.get("/card/test")
def card_test_state():
    return {"running": _card_tester.running, "test": _card_tester.state}


@app.post("/card/test")
def card_test_start(request: Request, kind: str):
    """Run Intel's own tests on the card, with nothing else on it."""
    _chat_owner(request)
    if kind not in card_test.KINDS:
        return {"ok": False, "error": f"choose one of {', '.join(card_test.KINDS)}"}
    if max_card.CARD is None:
        return {"ok": False, "error": "No Intel Max card was found"}
    if _loading or _chats_here() or _checking:
        return {"ok": False, "error": "The card is busy. Try again when it is done"}
    if _loaded:
        return {"ok": False, "error": "Eject the model first. The test needs the card to itself"}

    def others():
        # Two of the full tests take almost all of the card's memory.
        if sum(p["memory"] for p in max_card.programs(os.getpid()) or [] if not p["ours"]) > 2 ** 28:
            return "Another program is using the card. The Card page shows which one. Close it first"
        return None

    if why := others():
        return {"ok": False, "error": why}
    try:
        _card_tester.claim(kind)
    except card_test.Busy as exc:
        return {"ok": False, "error": str(exc)}

    def work():
        try:
            with _turns.alone(), _load_lock:
                documents.helper.stop()
                if why := "A model was loaded just before the test" if _loaded else others():
                    return _card_tester.refuse(why)
                _card_tester.run(_smi_id(), card_test.limits(max_card.number()))
        except Exception as exc:                                    # noqa: BLE001
            log("error", f"card test: {exc}")
            _card_tester.refuse("The test could not start")

    threading.Thread(target=work, daemon=True).start()
    return {"ok": True}


@app.post("/card/test/stop")
def card_test_stop(request: Request):
    _chat_owner(request)
    _card_tester.stop()
    return {"ok": True}


@app.get("/report")
def problem_report(request: Request):
    """A text about this computer, the card and recent problems, for a GitHub issue. Private things are taken out, see report.py."""
    _chat_owner(request)
    return {"text": report.make(max_card.read(_xpu_temps), list(_loaded), list(_events), own_tools.private() + [web.settings()["address"]])}


@app.get("/system")
def system():
    """Hardware inventory and runtime configuration."""
    gpus = []

    # The Intel card — the one this server actually runs on.
    smi = _xpu_smi()
    hw = _hwmon_temps()
    xt = _xpu_temps()
    try:
        props = torch.xpu.get_device_properties(0)
        name, total = props.name, props.total_memory
    except Exception:                                            # noqa: BLE001
        name, total = "Intel GPU", 0
    gpus.append({
        "vendor": "Intel", "name": name,
        "mem_used_mb": smi["mem_used_mb"],
        "mem_total_mb": round(total / 1048576) if total else None,
        "util_percent": smi["util_percent"],
        "temp_c": xt["core"] if xt["core"] is not None else (smi["temp_c"] or hw["gpu"]),
        "mem_temp_c": xt["mem"],
        "power_w": smi["power_w"], "freq_mhz": smi["freq_mhz"],
        "in_use": True,
        "note": "Serving models via PyTorch XPU",
        "temp_note": None if (xt["core"] is not None) else
                     "Temperature needs root: run "
                     "local-llm-systemwide/enable-gpu-temps.sh to allow the "
                     "one read-only xpu-smi call that reports it.",
    })

    # Any NVIDIA cards are visible but unusable: this is a torch+xpu build with
    # no CUDA runtime, and OpenVINO's GPU plugin does not support Ponte Vecchio,
    # which is why we are on PyTorch XPU in the first place.
    for g in _nvidia_smi():
        g["in_use"] = False
        g["note"] = ("Detected but not used — this PyTorch build is XPU-only "
                     "(torch.cuda unavailable)")
        gpus.append(g)

    try:
        import transformers
        tv = transformers.__version__
    except Exception:                                            # noqa: BLE001
        tv = "unknown"

    return {
        "gpus": gpus,
        "cpu": _cpu(),
        "runtime": {
            "device": DEVICE,
            "dtype": "bfloat16",
            "attn_implementation": "eager",
            "residency": "one model at a time",
            "preload": os.environ.get("PRELOAD", "") or "none",
            "torch": torch.__version__,
            "transformers": tv,
            "cuda_available": torch.cuda.is_available(),
            "xpu_available": torch.xpu.is_available(),
            "models_dir": str(MODELS_DIR),
        },
        "defaults": DEFAULTS,
    }


@app.post("/admin/defaults")
def set_defaults(temperature: float | None = None, top_p: float | None = None,
                 max_tokens: int | None = None):
    """Values applied when a chat request does not specify its own."""
    if temperature is not None:
        DEFAULTS["temperature"] = max(0.0, min(2.0, temperature))
    if top_p is not None:
        DEFAULTS["top_p"] = max(0.01, min(1.0, top_p))
    if max_tokens is not None:
        DEFAULTS["max_tokens"] = max(16, min(32768, max_tokens))
    return {"ok": True, "defaults": DEFAULTS}


@app.post("/admin/memory")
def set_memory(system_gb: int | None = None, name: str | None = None, context: int | None = None,
               chats: int | None = None, engine: str | None = None):
    """How much system memory models may use, one model's context (0 is automatic) and how many
    chats it answers at once.
    Used from the next load on."""
    if name is not None and name not in discover():
        return {"ok": False, "error": f"unknown model {name!r}"}
    if chats is not None and (name is None or chats not in memory_plan.CHATS):
        return {"ok": False, "error": f"name a model and choose one of {memory_plan.CHATS} chats"}
    if engine is not None and (name is None or engine not in vllm_engine.MODES):
        return {"ok": False, "error": f"name a model and choose one of {vllm_engine.MODES}"}
    if engine == "vllm" and (why := vllm_engine.problem(fresh=True) if vllm_engine.support(discover()[name]) else "vLLM is not offered for this model."):
        return {"ok": False, "error": why}
    return {"ok": True, **memory_plan.save(system_gb, name, context, chats, engine)}


@app.post("/admin/load")
def admin_load(name: str):
    if name not in discover():
        return {"ok": False, "error": f"unknown model {name!r}"}
    t0 = time.time()
    already = name in _loaded
    try:
        get_model(name)
    except HTTPException as exc:
        return {"ok": False, "error": exc.detail}
    return {"ok": True, "model": name, "already_loaded": already,
            "load_seconds": round(time.time() - t0, 1), "loaded": sorted(_loaded)}


@app.post("/admin/speedcheck")
def admin_speedcheck(name: str):
    """Check a loaded GGUF model's speed again."""
    engine, path = _loaded.get(name), discover().get(name)
    if not isinstance(engine, gguf_engine.Engine) or not path:
        return {"ok": False, "error": "Load the model first. Only GGUF models can be checked."}
    if not start_speed_check(name, engine, path):
        return {"ok": False, "error": "A speed check is already running"}
    return {"ok": True}


@app.post("/admin/unload")
def admin_unload(name: str):
    if name not in _loaded:
        return {"ok": False, "error": f"{name!r} is not loaded"}
    with _turns.alone(), _load_lock:
        _unload_locked(name)
        if not _loaded:
            documents.helper.stop()             # an ejected card is an empty card
    return {"ok": True, "model": name, "loaded": sorted(_loaded)}


def _described(found) -> list[dict]:
    """Hugging Face records as the Discover page shows them."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    try:
        vram = torch.xpu.get_device_properties(0).total_memory
    except Exception:                                            # noqa: BLE001
        vram = 0
    disk = shutil.disk_usage(MODELS_DIR).free if MODELS_DIR.exists() else 0
    system = memory_plan.settings()["system_gb"] * 1024 ** 3
    installed = set(discover())
    out = []
    originals = hub.originals(found, CONFIG_MAPPING_NAMES)
    listed = {m.id for m in found}
    for m in found:
        copy = None
        if m.id in originals:
            copy, m = m.id, originals[m.id]
            if m.id in listed:
                continue
            listed.add(m.id)
        r = hub.describe(m, vram, disk, CONFIG_MAPPING_NAMES, system)
        for v in r["versions"]:
            v["installed"] = _gguf_name(v["files"][0]) in installed
            v["can_see"] = gguf_engine.vision_file(v["files"][0]).is_file()
        r["installed"] = m.id.split("/")[-1].lower() in installed
        r["instead_of"] = copy
        out.append(r)
    return out


def _gguf_name(file: str) -> str:
    """The name an installed GGUF file gets in the model list."""
    return gguf_engine.SPLIT.sub("", Path(file).stem).lower()


@app.get("/admin/catalog")
def catalog():
    """Popular models that suit this card."""
    found = hub.popular()
    if not found:
        return {"ok": False, "error": "Hugging Face could not be reached."}
    return {"ok": True, "results": _described(found)}


@app.get("/admin/events")
def events():
    return {"events": list(_events)}


@app.get("/admin/search")
def search(q: str = "", limit: int = 24):
    """Search Hugging Face, judging each result against what this server can run."""
    try:
        return {"ok": True, "results": _described(hub.search(q.strip(), max(1, min(40, limit))))}
    except Exception as exc:                                     # noqa: BLE001
        return {"ok": False, "error": f"Hugging Face search failed: {str(exc)[:200]}"}


def _finish_gguf(d: downloads.Download) -> None:
    """Move the files into place, so a half-finished model never shows up in the list."""
    for f in d.note["files"]:
        to = gguf_engine.GGUF_DIR / Path(f["name"]).name
        if f["name"] == d.note.get("vision"):
            to = gguf_engine.vision_file(Path(d.note["for"]).name)
            to.parent.mkdir(exist_ok=True)
        os.replace(d.folder / f["name"], to)
    shutil.rmtree(d.folder, ignore_errors=True)


def _finish_full(d: downloads.Download) -> None:
    (d.folder / INCOMPLETE).unlink()


INCOMING = gguf_engine.GGUF_DIR / ".incoming"
_downloads.find(INCOMING, _finish_gguf)
_downloads.find(MODELS_DIR, _finish_full)


def _odd_formats(repo: str, files: list[str]) -> list[int]:
    """Formats in this version that the engine cannot read, from the start of its first and last file."""
    used = set()
    for name in dict.fromkeys((files[0], files[-1])):
        try:
            used |= gguf_file.remote(*downloads._address(repo, name, "main"))
        except Exception:                                        # noqa: BLE001
            pass                            # the download says what is wrong, and loading checks again
    return gguf_file.unknown(used)


@app.post("/admin/install")
def admin_install(repo: str, version: str = ""):
    """Download a Hugging Face model. version is the first file of a GGUF version. A model that can
    see comes with its vision part, and if only that is missing, only that is downloaded."""
    # Strict on purpose: the last segment becomes a directory name, and a failed
    # download removes that directory. "Qwen/" would name MODELS_DIR itself.
    if not REPO_RE.fullmatch(repo):
        return {"ok": False, "error": "expected a repo id like Qwen/Qwen3-8B"}

    if version:
        # Only files that Hugging Face lists for this repo are ever asked for.
        found = hub.details([repo])
        r = _described(found)[0] if found else {"versions": [], "problem": "Hugging Face does not have this model"}
        v = next((v for v in r["versions"] if v["files"][0] == version), None)
        if r["problem"] or not v or v["problem"]:
            return {"ok": False, "error": r["problem"] or (v or {}).get("problem") or "no such version"}
        see = None if v["can_see"] else r["vision"]
        if v["installed"] and not see:
            return {"ok": False, "error": "this version is already installed"}
        note = {"repo": repo, "wanted": [], "size": 0}
        if not v["installed"]:
            if odd := _odd_formats(repo, v["files"]):
                other = next((x["label"] for x in r["versions"] if not x["problem"] and x is not v), None)
                return {"ok": False, "error": f"{gguf_file.problem(version, odd)}. " + (f"Try {other} instead" if other else "This model cannot run here")}
            note.update(wanted=v["files"], size=v["size"])
        if see:
            note.update(wanted=[*note["wanted"], see["file"]], size=note["size"] + see["size"],
                        vision=see["file"], **{"for": version})
        key, dest = f"{repo} {v['label']}", INCOMING / _gguf_name(version)
        if v["installed"]:
            key, dest = f"{repo} vision part", INCOMING / (gguf_engine.vision_file(version).stem.lower() + "-vision")
        return _start_download(dest, {"key": key, **note}, _finish_gguf)

    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    if original := hub.originals(hub.details([repo]), CONFIG_MAPPING_NAMES).get(repo):
        log("download", f"{repo} is a copy of {original.id} with changed files, installing the original")
        repo = original.id
    dest = MODELS_DIR / repo.split("/")[-1]
    if dest.exists() and not (dest / INCOMPLETE).exists():
        return {"ok": False, "error": f"{dest.name} is already installed"}

    return _start_download(dest, {"key": repo, "repo": repo, "skip": ["*.gguf", "*.onnx", "original/*", "*.pth"],
                                  "needs": "config.json"}, _finish_full)


def _start_download(dest: Path, note: dict, finish) -> dict:
    try:
        d = _downloads.add(dest, note, finish)
    except (downloads.Failed, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    waits = d.status == "waiting"
    log("download", f"{'waiting:' if waits else 'starting'} {note['key']}")
    return {"ok": True, "repo": note["key"], "waiting": waits}


@app.get("/admin/downloads")
def admin_downloads():
    return {"downloads": _downloads.listing()}


@app.post("/admin/downloads/{what}")
def change_download(what: str, repo: str):
    """pause, continue, cancel, or first to be the next one that starts. Cancelling removes what was downloaded so far."""
    try:
        _downloads.act(repo, what)
    except (downloads.Failed, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True}


@app.post("/admin/delete")
def admin_delete(name: str):
    """Remove an installed model from disk."""
    models = discover()
    if name not in models:
        return {"ok": False, "error": f"unknown model {name!r}"}
    if name in _loaded:
        return {"ok": False, "error": "unload it before deleting"}
    if models[name].is_file():
        for p in gguf_engine.parts(models[name]):
            p.unlink(missing_ok=True)
        see = gguf_engine.vision(models[name])
        if see and not any(p.suffix == ".gguf" and gguf_engine.vision_file(p.name) == see for p in discover().values()):
            see.unlink()                # no other version of the model is left that uses it
    else:
        shutil.rmtree(models[name], ignore_errors=True)
    log("model", f"deleted {name} from disk")
    return {"ok": True, "deleted": name}


def _prepare(req: ChatRequest, tok, model):
    msgs = [m.plain() for m in req.messages]
    extra = {} if req.enable_thinking is None else {"enable_thinking": req.enable_thinking}
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **extra)
    inputs = tok(text, return_tensors="pt").to(DEVICE)
    temp = req.temperature if req.temperature is not None else DEFAULTS["temperature"]
    top_p = req.top_p if req.top_p is not None else DEFAULTS["top_p"]
    max_new = req.max_tokens if req.max_tokens is not None else DEFAULTS["max_tokens"]

    kwargs = dict(
        **inputs,
        max_new_tokens=max_new,
        pad_token_id=model.config.pad_token_id,
    )
    # temperature 0 means greedy; HF errors on do_sample=True with temperature=0
    if temp and temp > 0:
        kwargs.update(do_sample=True, temperature=temp, top_p=top_p)
        if req.top_k is not None:
            kwargs["top_k"] = max(0, req.top_k)
    else:
        kwargs.update(do_sample=False)
    if req.repetition_penalty is not None and req.repetition_penalty > 0:
        kwargs["repetition_penalty"] = req.repetition_penalty
    if req.seed is not None:
        torch.manual_seed(req.seed)
    return inputs, kwargs


class _Monitor(StoppingCriteria):
    """Counts real tokens, and ends generation once the client has gone."""

    def __init__(self, prompt_len: int):
        self.prompt_len = prompt_len
        self.tokens = 0
        self.stop = threading.Event()

    def __call__(self, input_ids, scores, **_):
        self.tokens = int(input_ids.shape[1]) - self.prompt_len
        return torch.full((input_ids.shape[0],), self.stop.is_set(),
                          dtype=torch.bool, device=input_ids.device)


def _speed(tokens: int, seconds: float, ttft: float | None) -> float | None:
    """Tokens per second while writing, without the time spent reading the prompt."""
    left = seconds - (ttft or 0)
    return round((tokens - 1 if ttft else tokens) / left, 2) if left > 0 and tokens > 1 else None


def _record(name: str, tokens: int, seconds: float, ttft: float | None = None) -> None:
    _recent.append({
        "model": name,
        "tokens": tokens,
        "seconds": round(seconds, 2),
        "tok_s": _speed(tokens, seconds, ttft),
        "ttft": round(ttft, 2) if ttft else None,
        "at": int(time.time()),
    })


def _engine_body(req: ChatRequest) -> dict:
    def pick(name):
        v = getattr(req, name)
        return DEFAULTS[name] if v is None else v

    body = {"messages": [m.plain() for m in req.messages],
            **{k: pick(k) for k in ("temperature", "top_p", "max_tokens")}}
    for k in ("tools", "tool_choice", "parallel_tool_calls", "response_format", "stop", "min_p",
              "presence_penalty", "frequency_penalty"):
        if (v := getattr(req, k)) is not None:
            body[k] = v
    if req.structured:
        # Programs read these replies, so thoughts are kept apart from the answer.
        body["reasoning_format"] = "auto"
        if req.max_tokens is None:
            del body["max_tokens"]      # half a tool call or half a JSON object is of no use
    if req.top_k is not None:
        body["top_k"] = max(0, req.top_k)
    if req.repetition_penalty is not None and req.repetition_penalty > 0:
        body["repeat_penalty"] = req.repetition_penalty
    if req.seed is not None:
        body["seed"] = req.seed
    if req.enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": req.enable_thinking}
    return body


def _engine_finish(name: str, done: dict, seconds: float) -> tuple[dict, dict]:
    """Record a finished engine reply; return (usage, stats) for the client."""
    usage, t = done["usage"], done["timings"]
    n = usage.get("completion_tokens", 0)
    ttft = (t.get("prompt_ms") or 0) / 1000
    _record(name, n, seconds, ttft)
    log("chat", f"{name}: {usage.get('prompt_tokens', 0)} prompt + {n} generated "
                f"tokens in {seconds:.1f}s")
    return ({k: usage.get(k, 0) for k in
             ("prompt_tokens", "completion_tokens", "total_tokens")},
            {"tokens_per_second": _speed(n, seconds, ttft),
             "time_to_first_token": round(ttft, 3),
             "generation_time": round(seconds, 2)})


def _add_call(calls: dict, piece: dict) -> None:
    """Join the streamed pieces of a tool call."""
    c = calls.setdefault(piece.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
    c["id"] = piece.get("id") or c["id"]
    for k, v in (piece.get("function") or {}).items():
        c["function"][k] = c["function"].get(k, "") + (v or "")


@app.exception_handler(HTTPException)
async def _error(request: Request, exc: HTTPException):
    """OpenAI clients look for error.message, Studio for detail."""
    return JSONResponse({"detail": exc.detail, "error": {"message": str(exc.detail), "code": exc.status_code,
                         "type": "invalid_request_error" if exc.status_code < 500 else "server_error"}}, exc.status_code)


@app.post("/v1/chat/completions")
def chat(req: ChatRequest, request: Request):
    # Reject unknown model ids rather than silently substituting one. Only one
    # model is resident at a time, so a stray request (Open WebUI fires
    # background title/tag generations) must not evict the loaded model.
    if req.model not in discover():
        raise HTTPException(
            status_code=404,
            detail=f"unknown model {req.model!r}; available: {sorted(discover())}",
        )

    name = req.model
    seen = sum(m.pictures for m in req.messages)
    if seen > pictures.MOST:
        raise HTTPException(status_code=400, detail=f"{seen} pictures are too many for one request. The most is {pictures.MOST}")
    if seen and not describe(discover()[name]).get("can_see"):
        raise HTTPException(status_code=400, detail=f"{name} cannot see pictures")
    for m in req.messages:
        m.plain()                       # refuse what cannot be sent before loading anything
    if req.structured:
        facts = describe(discover()[name])
        if facts["engine"] != "llama.cpp":
            raise HTTPException(status_code=400, detail=f"{name}: tools and structured answers need a GGUF model")
        if req.tools and req.tool_choice != "none" and not facts.get("can_use_tools"):
            raise HTTPException(status_code=400, detail=f"{name} was not made to use tools")
    if req.web:
        facts = describe(discover()[name])
        if not req.stream or req.structured:
            raise HTTPException(status_code=400, detail="Web access works only with stream, and without other tools or structured answers")
        if facts["engine"] != "llama.cpp" or not facts.get("can_use_tools"):
            raise HTTPException(status_code=400, detail=f"{name} cannot use tools, so it cannot use the web")
        if web.settings()["service"] == "off":
            raise HTTPException(status_code=400, detail="Choose a search service under Settings first")
    if req.documents:
        _chat_owner(request)
        if not req.stream or req.structured or req.web:
            raise HTTPException(status_code=400, detail="Documents work only with stream, and without the web, other tools or structured answers")
        _documents(documents.about, req.documents)
    if req.own_tools:
        _chat_owner(request)
        if any(_known_tools(own_tools.is_program, t) for t in req.own_tools) and not _program_user(request):
            raise HTTPException(status_code=403, detail=f"{PROGRAMS_FOR} Turn those tools off in this chat")
        if not req.stream or req.structured or req.web or req.documents:
            raise HTTPException(status_code=400, detail="Your own tools work only with stream, and without the web, documents, other tools or structured answers")
        facts = describe(discover()[name])
        if facts["engine"] != "llama.cpp" or not facts.get("can_use_tools"):
            raise HTTPException(status_code=400, detail=f"{name} was not made to use tools")
    entry = get_model(name)
    if seen and not getattr(entry, "vision", None):
        raise HTTPException(status_code=400, detail=f"{name} was loaded before its vision part was added. Eject it and load it again")
    cid = f"xpu-{uuid.uuid4().hex[:20]}"
    created = int(time.time())

    engine = entry if isinstance(entry, ENGINES) else None
    tok, model = (None, None) if engine else entry

    if engine and not req.stream:
        parts, thoughts, calls, done = [], [], {}, {}
        with _chat_turn(engine):
            t0 = time.time()
            try:
                for kind, item in engine.chat(_engine_body(req)):
                    if kind == "text":
                        parts.append(item)
                    elif kind == "delta":
                        thoughts.append(item.get("reasoning_content") or "")
                        for c in item.get("tool_calls") or []:
                            _add_call(calls, c)
                    else:
                        done = item
            except gguf_engine.Refused as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:                             # noqa: BLE001
                log("error", f"{name}: {exc}")
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            dt = time.time() - t0
        usage, stats_ = _engine_finish(name, done, dt)
        return {
            "id": cid, "object": "chat.completion", "created": created, "model": name,
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": "".join(parts) or (None if calls else ""),
                                     **({"reasoning_content": t} if (t := "".join(thoughts)) else {}),
                                     **({"tool_calls": list(calls.values())} if calls else {})},
                         "finish_reason": done["reason"]}],
            "usage": usage,
            "metrics": {"decode_throughput (tokens/s)": stats_["tokens_per_second"],
                        "duration (s)": round(dt, 2)},
        }

    if req.stream:
        def event(delta, finish=None, **extra):
            return "data: " + json.dumps({
                "id": cid, "object": "chat.completion.chunk",
                "created": created, "model": name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                **extra,
            }) + "\n\n"

        def gen_engine():
            with _chat_turn(engine):
                body = _engine_body(req)
                if req.progress and isinstance(engine, gguf_engine.Engine):
                    body["return_progress"] = True
                t0, pieces, upstream = time.time(), 0, engine.chat(body)
                finished = False
                try:
                    for kind, item in upstream:
                        if kind == "text":
                            pieces += 1
                            yield event({"content": item})
                        elif kind == "delta":
                            pieces += 1
                            yield event(item)
                        elif kind == "progress":
                            yield event({}, progress={k: item.get(k, 0) for k in ("total", "cache", "processed", "time_ms")})
                        else:
                            finished = True
                            usage, stats_ = _engine_finish(name, item, time.time() - t0)
                            yield event({}, item["reason"], usage=usage, stats=stats_)
                            yield "data: [DONE]\n\n"
                except Exception as exc:                         # noqa: BLE001
                    finished = True
                    log("error", f"{name}: {exc}")
                    yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n"
                finally:
                    upstream.close()
                    if not finished:
                        log("chat", f"{name}: about {pieces} generated tokens in "
                                    f"{time.time() - t0:.1f}s (stopped by client)")

        can_look = isinstance(engine, gguf_engine.Engine) and describe(discover()[name]).get("can_use_tools")

        def gen_documents():
            """For models without tools: they get the passages for the question, and cannot look further."""
            messages = [m.plain() for m in req.messages]
            count, context = (engine.count, engine.context) if hasattr(engine, "count") else (lambda text: len(text) // 3, getattr(engine, "context", None) or 16384)
            first = documents.Reader(req.documents, count, context, can_search=False).begin(messages)
            req.messages[:] = [Message(**m) for m in messages]
            yield event({}, documents={"id": 0, "kind": "search", "what": "", "state": "done", "found": first})
            with closing(gen_engine() if engine else gen()) as reply:
                yield from reply

        def gen_web():
            body = _engine_body(req)
            if req.progress:
                body["return_progress"] = True
            t0, tokens, steps, finished = time.time(), 0, 0, False

            def ask(body):
                with _chat_turn(engine), closing(engine.chat(body)) as reply:
                    began = time.time()
                    for kind, item in reply:
                        yield kind, {**item, "seconds": time.time() - began} if kind == "done" else item

            what, look, talk = "tools" if req.own_tools else "documents" if req.documents else "web", None, None
            try:
                if what != "web":
                    look = own_tools.Reader(req.own_tools, _approvals, engine.count, engine.context) if req.own_tools \
                        else documents.Reader(req.documents, engine.count, engine.context)
                talk = web.converse(body, ask, engine.count, engine.context, req.web_links, look)
                for kind, item in talk:
                    if kind == "text":
                        yield event({"content": item})
                    elif kind == "progress":
                        yield event({}, progress={k: item.get(k, 0) for k in ("total", "cache", "processed", "time_ms")})
                    elif kind == "waiting":
                        yield event({})
                    elif kind == "web":
                        steps += item.get("state") == "running"
                        yield event({}, **{what: item})
                    else:
                        usage, stats_ = _engine_finish(name, item, item["seconds"])
                        tokens += usage["completion_tokens"]
                        if kind == "done":
                            finished = True
                            if steps:       # what was looked for is private, so only the number is noted
                                log(what, f"{name}: {steps} {'tool calls' if what == 'tools' else 'searches and pages'}, {tokens} generated tokens in {time.time() - t0:.1f}s")
                            yield event({}, item["reason"], usage=usage, stats=stats_)
                            yield "data: [DONE]\n\n"
            except Exception as exc:                             # noqa: BLE001
                finished = True
                log("error", f"{name}: {exc}")
                yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n"
            finally:
                if talk:
                    talk.close()
                if req.own_tools and look:
                    look.close()
                if not finished:
                    log("chat", f"{name}: an answer with {what} was stopped after {time.time() - t0:.1f}s")

        def gen():
            with _chat_turn():
                try:
                    inputs, kwargs = _prepare(req, tok, model)
                except Exception as exc:                         # noqa: BLE001
                    log("error", f"{name}: {exc}")
                    yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n"
                    return
                prompt_n = int(inputs["input_ids"].shape[1])
                mon = _Monitor(prompt_n)
                streamer = TextIteratorStreamer(tok, skip_prompt=True,
                                                skip_special_tokens=False)
                clean = full_models.cleaner(tok)
                kwargs["streamer"] = streamer
                kwargs["stopping_criteria"] = StoppingCriteriaList([mon])
                failure = []

                def work():
                    # Without end() a crash here would leave the reader waiting
                    # forever while holding its turn.
                    try:
                        model.generate(**kwargs)
                    except Exception as exc:                     # noqa: BLE001
                        failure.append(str(exc))
                        streamer.end()

                thread = threading.Thread(target=work, daemon=True)
                t0 = time.time()
                ttft = None
                finished = False
                thread.start()
                try:
                    if opening := full_models.opening(tok, inputs):
                        yield event({"content": opening})
                    for piece in streamer:
                        if not (piece := clean(piece)):
                            continue
                        if ttft is None:
                            ttft = time.time() - t0
                        yield event({"content": piece})
                    finished = True
                finally:
                    # Also reached when the client disconnects mid-stream: stop
                    # the GPU work before the lock is released.
                    mon.stop.set()
                    thread.join()
                    dt = time.time() - t0
                    n = mon.tokens
                    if n:
                        _record(name, n, dt, ttft)
                    log("chat", f"{name}: {prompt_n} prompt + {n} generated tokens in {dt:.1f}s"
                                + ("" if finished else " (stopped by client)"))

                if failure:
                    log("error", f"{name}: {failure[0]}")
                    yield f"data: {json.dumps({'error': {'message': failure[0]}})}\n\n"
                    return
                reason = "length" if n >= kwargs["max_new_tokens"] else "stop"
                yield event({}, reason, usage={
                    "prompt_tokens": prompt_n, "completion_tokens": n,
                    "total_tokens": prompt_n + n,
                }, stats={
                    "tokens_per_second": _speed(n, dt, ttft),
                    "time_to_first_token": round(ttft, 3) if ttft else None,
                    "generation_time": round(dt, 2),
                })
                yield "data: [DONE]\n\n"

        async def guarded():
            # Close the generator explicitly so a disconnect stops it now rather
            # than whenever it is garbage collected.
            if req.web or req.own_tools or (req.documents and can_look):
                it = gen_web()
            elif req.documents:
                it = gen_documents()
            else:
                it = gen_engine() if engine else gen()
            try:
                async for chunk in iterate_in_threadpool(it):
                    yield chunk
            finally:
                it.close()

        return StreamingResponse(guarded(), media_type="text/event-stream")

    with _chat_turn():
        inputs, kwargs = _prepare(req, tok, model)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**kwargs)
        dt = time.time() - t0
        new = out[0][inputs["input_ids"].shape[1]:]
        text = full_models.opening(tok, inputs) + full_models.cleaner(tok)(tok.decode(new, skip_special_tokens=False))
        prompt_n = int(inputs["input_ids"].shape[1])
        _record(name, int(len(new)), dt)
        log("chat", f"{name}: {prompt_n} prompt + {len(new)} generated tokens in {dt:.1f}s")
        reason = "length" if len(new) >= kwargs["max_new_tokens"] else "stop"

    return {
        "id": cid, "object": "chat.completion", "created": created, "model": name,
        "choices": [{"index": 0,
                     "message": {"role": "assistant", "content": text},
                     "finish_reason": reason}],
        "usage": {"prompt_tokens": prompt_n, "completion_tokens": int(len(new)),
                  "total_tokens": prompt_n + int(len(new))},
        "metrics": {"decode_throughput (tokens/s)": round(len(new) / dt, 2) if dt else None,
                    "duration (s)": round(dt, 2)},
    }


class SwarmRequest(BaseModel):
    model: str
    job: str
    workers: int = 4
    tasks: list[dict] | None = None     # a plan the user has checked; otherwise the planner makes one
    plan_only: bool = False
    thinking: bool = False
    review: bool = False                # look for mistakes before the final answer
    team: dict | None = None            # roles, see swarm.clean_team
    in_turn: bool = False               # one worker after the other
    build: bool = False                 # and each sees the results before its own
    folder: str = ""                    # the workers may use the files in it, see swarm_files.py
    programs: bool = False              # and run programs on a copy of it, see sandbox.py
    own_tools: list[str] = Field(default=[], max_length=own_tools.MOST_SERVERS)     # the workers may use these, see own_tools.py
    web: StrictBool = False             # the workers and the reviewer may use the web, see web.py


_approvals = swarm_files.Approvals()


class Answer(BaseModel):
    key: str
    approved: StrictBool
    note: str = ""


@app.get("/swarm/folders")
def swarm_folders():
    return {"base": str(swarm_files.BASE), "folders": swarm_files.folders(), "no_programs": sandbox.problem(), "web": True, "own_tools": True}


@app.post("/swarm/folders")
def new_folder(name: str):
    try:
        return {"name": swarm_files.create(name), "folders": swarm_files.folders()}
    except (swarm_files.Refused, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/swarm/answer")
@app.post("/tools/answer")
def answer_change(answer: Answer):
    """The user approves or declines one change that a worker wants to make, or one call of their own tools."""
    return {"ok": _approvals.answer(answer.key, answer.approved, answer.note)}


# ---------- the user's own tools ----------
class NewTools(BaseModel):
    address: str = Field(max_length=2000)
    key: str = Field(default="", max_length=4000)
    name: str = Field(default="", max_length=200)


class Pasted(BaseModel):
    text: str = Field(max_length=20000)


class NewProgram(BaseModel):
    command: list[str] = Field(max_length=200)
    env: dict[str, str] = {}
    name: str = Field(default="", max_length=200)


class ToolChange(BaseModel):
    tool: str | None = None             # None: all of this server
    on: StrictBool | None = None
    trusted: StrictBool | None = None


PROGRAMS_FOR = "Tools that run as programs can do anything the account can that Studio runs as, so only that account can use them."


def _same_account(request: Request) -> bool:
    return bool(request.scope["at_computer"]) and access.same_account(request.scope.get("client"), request.scope.get("server"))


def _program_user(request: Request) -> bool:
    return bool(request.scope.get("login_ok")) or _same_account(request)


def _known_tools(do, *a):
    try:
        return do(*a)
    except web.Failed as exc:
        raise HTTPException(status_code=400, detail=str(exc)[:1].upper() + str(exc)[1:]) from exc


def _own_tools(request: Request, do=None, *a, note: str = "", program: bool | None = None):
    """program: whether this is about a program. None: look at the tools it is about."""
    _chat_owner(request)
    if do and not request.scope["at_computer"]:
        raise HTTPException(status_code=403, detail="Tools can only be changed on the computer itself")
    if do and (program or program is None and _known_tools(own_tools.is_program, a[0])) and not _same_account(request):
        raise HTTPException(status_code=403, detail=f"{PROGRAMS_FOR} Sign in to the computer with it")
    try:
        done = do(*a) if do else None
        if note:
            log("tools", note)
        ours = _same_account(request)
        return {"servers": own_tools.listed(ours), "at_computer": bool(request.scope["at_computer"]), "programs": ours, "done": done}
    except web.Failed as exc:
        raise HTTPException(status_code=400, detail=str(exc)[:1].upper() + str(exc)[1:]) from exc


@app.get("/tools")
def tools_state(request: Request):
    return _own_tools(request)


@app.post("/tools")
def add_tools(new: NewTools, request: Request):
    return _own_tools(request, own_tools.add, new.address, new.key, new.name, note="a tool server was added", program=False)


@app.post("/tools/program/read")
def read_program(new: Pasted, request: Request):
    """What Studio would start for a pasted command. Starts nothing."""
    return _own_tools(request, own_tools.understand, new.text, program=True)


@app.post("/tools/program")
def add_program(new: NewProgram, request: Request):
    return _own_tools(request, own_tools.add_program, new.command, new.env, new.name, note="a tool that runs as a program was added", program=True)


@app.post("/tools/{which}/check")
def check_tools(which: str, request: Request):
    return _own_tools(request, own_tools.check, which)


@app.post("/tools/{which}")
def change_tools(which: str, choice: ToolChange, request: Request):
    return _own_tools(request, own_tools.change, which, choice.tool, choice.on, choice.trusted)


@app.delete("/tools/{which}")
def remove_tools(which: str, request: Request):
    return _own_tools(request, own_tools.remove, which, note="a tool server was removed")


TEAMS = Path(__file__).with_name("swarm-teams.json")
_teams_lock = threading.Lock()


def _teams() -> list[dict]:
    try:
        return [t for x in json.loads(TEAMS.read_text()) if (t := swarm.clean_team(x))["name"]]
    except (OSError, ValueError, TypeError):
        return []


def _save_teams(teams: list[dict]) -> list[dict]:
    tmp = TEAMS.with_suffix(".tmp")
    tmp.write_text(json.dumps(teams, indent=1))
    os.replace(tmp, TEAMS)
    return teams


@app.get("/swarm/teams")
def swarm_teams():
    return {"teams": _teams()}


@app.post("/swarm/teams")
def save_team(team: dict):
    """Save a team, in place of one with the same name."""
    team = swarm.clean_team(team)
    if not team["name"]:
        raise HTTPException(status_code=400, detail="Give the team a name")
    with _teams_lock:
        teams = _teams()
        at = next((i for i, t in enumerate(teams) if t["name"] == team["name"]), len(teams))
        if at >= 100:
            raise HTTPException(status_code=400, detail="There are 100 teams already. Delete one first.")
        teams[at:at + 1] = [team]
        return {"teams": _save_teams(teams)}


@app.post("/swarm/teams/delete")
def delete_team(name: str):
    with _teams_lock:
        return {"teams": _save_teams([t for t in _teams() if t["name"] != name])}


@app.post("/swarm")
def run_swarm(req: SwarmRequest, request: Request):
    """Several agents on one job (swarm.py). The events of all of them share one connection."""
    found, team = discover(), swarm.clean_team(req.team)
    wanted = swarm.models_of(team, req.model, 1 if req.in_turn or req.build else max(1, min(swarm.MOST, req.workers)), req.review)
    facts = {}
    for name in wanted:
        if name not in found:
            raise HTTPException(status_code=404, detail=f"unknown model {name!r}")
        facts[name] = describe(found[name])
        if facts[name]["engine"] != "llama.cpp":
            raise HTTPException(status_code=400, detail=f"{name}: a swarm needs a compressed (GGUF) model")
    files = None
    if req.folder:
        for name in {r["model"] or req.model for r in [*team["roles"], team["worker"]]}:
            if not facts[name].get("can_use_tools"):
                raise HTTPException(status_code=400, detail=f"{name} was not made to use tools, so it cannot work with files")
        try:
            files = swarm_files.Folder(req.folder)
        except swarm_files.Refused as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if req.programs:
        why = sandbox.problem() if files else "Choose a folder first."
        if why:
            raise HTTPException(status_code=400, detail=f"The workers cannot run programs. {why}")
    if req.web:
        if files:
            raise HTTPException(status_code=400, detail="Choose either files or the web. Text on a web page could talk a worker into changing your files")
        for name in {r["model"] or req.model for r in [*team["roles"], team["worker"], *([team["reviewer"]] if req.review else [])]}:
            if not facts[name].get("can_use_tools"):
                raise HTTPException(status_code=400, detail=f"{name} was not made to use tools, so it cannot use the web")
        if web.settings()["service"] == "off":
            raise HTTPException(status_code=400, detail="Choose a search service under Settings first")
    mine = None
    if req.own_tools:
        _chat_owner(request)
        if files or req.web:
            raise HTTPException(status_code=400, detail="Your own tools work without files and without the web, so that nothing private from one ends up in another")
        if any(_known_tools(own_tools.is_program, t) for t in req.own_tools) and not _program_user(request):
            raise HTTPException(status_code=403, detail=f"{PROGRAMS_FOR} Turn those tools off for this swarm")
        for name in {r["model"] or req.model for r in [*team["roles"], team["worker"]]}:
            if not facts[name].get("can_use_tools"):
                raise HTTPException(status_code=400, detail=f"{name} was not made to use tools")
        mine = _known_tools(own_tools.Reader, req.own_tools, _approvals, lambda text: count(text), 0)       # swarm.run knows the length of the chats
        if not mine.by:
            raise HTTPException(status_code=400, detail="Every tool chosen for this swarm is turned off. Turn some on under Tools")
    engines = get_models(wanted)

    def can_choose(name):
        return bool(facts[name].get("can_toggle_thinking"))

    def ask(messages, stop, max_tokens, schema, model, tools=None):
        name = model or req.model
        engine = engines[name]
        with _chat_turn(engine):
            if stop.is_set():
                return
            body = {"messages": messages, "max_tokens": max_tokens, "temperature": DEFAULTS["temperature"],
                    "top_p": DEFAULTS["top_p"], "reasoning_format": "auto", "return_progress": True}
            if can_choose(name):
                body["chat_template_kwargs"] = {"enable_thinking": req.thinking}
            if schema:
                body["response_format"] = {"type": "json_schema", "json_schema": {"name": "plan", "schema": schema}}
            if tools:
                # Precise edits need little imagination.
                body.update(temperature=min(0.3, DEFAULTS["temperature"]), tools=tools[0], tool_choice="auto" if tools[1] else "none", parallel_tool_calls=True)
            t0, thought, calls, reply = time.time(), False, {}, engine.chat(body)
            try:
                for kind, item in reply:
                    if kind == "text":
                        yield "text", item
                    elif kind == "delta":
                        for c in item.get("tool_calls") or []:
                            _add_call(calls, c)
                            if (c.get("function") or {}).get("name"):
                                yield "calling", c["function"]["name"]
                        if not thought and item.get("reasoning_content"):
                            thought = True
                            yield "thinking", True
                    elif kind == "progress":
                        yield "progress", round(100 * item.get("processed", 0) / max(1, item.get("total", 0)))
                    elif kind == "done":
                        usage, stats_ = _engine_finish(name, item, time.time() - t0)
                        if calls:
                            yield "calls", list(calls.values())
                        yield "done", {"tokens": usage["completion_tokens"], "speed": stats_["tokens_per_second"],
                                       "reason": item["reason"]}
                    # Also between thoughts, which are not passed on.
                    if stop.is_set():
                        return
            finally:
                reply.close()

    def count(text):
        return max(e.count(text) for e in engines.values())

    async def stream():
        contexts = {n: e.context for n, e in engines.items()}
        it = swarm.run(req.job, req.workers, contexts.get(req.model) or min(contexts.values()), ask,
                       count, req.tasks, req.plan_only,
                       req.thinking or not all(map(can_choose, engines)), req.review, team, contexts, req.in_turn, files, _approvals, req.build,
                       sandbox.run if req.programs else None, web.Browser(count) if req.web else None, mine)
        try:
            async for event in iterate_in_threadpool(it):
                if event["type"] in ("failed", "error"):
                    log("error", f"swarm with {' and '.join(engines)}: {event['error']}")
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            it.close()

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/loader", response_class=HTMLResponse)
def loader():
    """The older model-loading console."""
    return (Path(__file__).parent / "loader.html").read_text()


@app.get("/", response_class=HTMLResponse)
def studio():
    """The main app: chat, model discovery, installed models, developer tools."""
    return (Path(__file__).parent / "studio.html").read_text()


@app.get("/fonts/STIX2Math.woff2")
def math_font():
    """The font for formulas in replies. Other fonts often cannot stretch brackets and roots."""
    return Response((Path(__file__).parent / "fonts/STIX2Math.woff2").read_bytes(), media_type="font/woff2",
                    headers={"Cache-Control": "private, max-age=604800"})


@app.get("/dashboard", response_class=HTMLResponse)
def manager():
    """The original single-page manager."""
    return (Path(__file__).parent / "manager.html").read_text()


if __name__ == "__main__":
    name = os.environ.get("PRELOAD", "").strip()
    if name and name in discover():
        t0 = time.time()
        get_model(name)
        print(f"[xpu] {name} ready in {time.time() - t0:.0f}s", flush=True)
    elif name:
        print(f"[xpu] unknown PRELOAD model {name!r}; starting empty", flush=True)

    uvicorn.run(app, host=HOST, port=int(os.environ.get("PORT", "8001")), log_level="info")
