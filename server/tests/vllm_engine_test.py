"""
Tests of the vLLM engine without the card: a stand-in server answers from inside the real container.
Run: python server/tests/vllm_engine_test.py
"""
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import memory_plan                                                # noqa: E402
import vllm_engine as v                                           # noqa: E402

TMP = Path(tempfile.mkdtemp())
GB = 1024 ** 3
QWEN = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "num_hidden_layers": 36, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "hidden_size": 4096, "max_position_embeddings": 40960}
STAND_IN = r'''
import http.server, json, os, socket, socketserver, sys, time
class H(http.server.BaseHTTPRequestHandler):
    def address_string(self): return "-"
    def log_message(self, *a): pass
    def send(self, code, d):
        b = json.dumps(d).encode(); self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.send(200, {})
    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize": return self.send(200, {"count": len(d["prompt"].split())})
        said = d["messages"][0]["content"]
        if said == "bad": return self.send(400, {"error": {"message": "too long"}})
        self.send_response(200); self.end_headers()
        say = lambda x: (self.wfile.write(b"data: " + json.dumps(x).encode() + b"\n\n"), self.wfile.flush())
        if said == "facts":
            try: open("/model/x", "w"); wrote = True
            except OSError: wrote = False
            try: open("/opt/x", "w"); wrote = True
            except OSError: pass
            words = [json.dumps({"wrote": wrote, "net": sorted(os.listdir("/sys/class/net")), "asked": d, "args": sys.argv[1:], "home": os.listdir("/home")})]
        elif said == "forever": words = ("w " for _ in range(10**6))
        else: words = ["Hel", "lo"]
        try:
            for w in words:
                say({"choices": [{"delta": {"content": w}}]})
                if said == "forever": time.sleep(0.02)
        except OSError:
            open("/cache/stopped", "w").write("yes"); return
        if said == "dies": os._exit(3)
        say({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        say({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})
        self.wfile.write(b"data: [DONE]\n\n")
class S(socketserver.ThreadingMixIn, socketserver.UnixStreamServer): daemon_threads = True
S(next(a for a in sys.argv if a.startswith("--uds="))[6:], H).serve_forever()
'''


def model(name, cfg):
    d = TMP / name; d.mkdir(exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg)); (d / "model.safetensors").write_bytes(b"x" * 1000)
    return d


qwen = model("qwen3-8b", QWEN)
untested = model("llama", {**QWEN, "architectures": ["LlamaForCausalLM"]})


def which_models():
    assert v.support(qwen) == "checked" and v.support(untested) == "untested"
    assert v.support(model("q", {**QWEN, "quantization_config": {"bits": 4}})) is None
    assert v.support(model("d", {**QWEN, "architectures": ["DFlashDraftModel"]})) is None
    assert v.support(model("e", {})) is None and v.support(TMP / "nothing.gguf") is None


def choosing():
    v.problem = lambda fresh=False: ""
    assert [v.choose("auto", n, qwen) for n in (1, 2, 8)] == [False, True, True]
    assert not v.choose("auto", 8, untested) and v.choose("vllm", 1, untested) and not v.choose("studio", 8, qwen)
    v.problem = lambda fresh=False: "missing"
    assert not v.choose("auto", 8, qwen), "without vLLM the model still loads in Studio's engine"


def sizes():
    assert v.cache_per_token(QWEN) == 147456
    assert v.cache_per_token({"num_hidden_layers": 48, "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 128, "total_ut_steps": 4}) == 1572864
    for chats in (1, 2, 4, 8):
        tokens, cache = v.plan(QWEN, 16 * GB, 48 * GB, chats)
        assert tokens % 1024 == 0 and 2048 <= tokens <= 40960
        assert 16 * GB + cache + v.WORK + memory_plan.CARD_RESERVE * 1024 ** 2 <= 48 * GB + 16 * chats * 147456, chats
    assert v.plan(QWEN, 16 * GB, 51498045440, 8) == v.plan(QWEN, 16 * GB, 51496333312, 8), "a little less free memory must not compile again"
    for weights, free in ((16 * GB, 20 * GB), (16 * GB, 0)):
        try: v.plan(QWEN, weights, free, 8); raise AssertionError("must not start")
        except memory_plan.DoesNotFit: pass


def settings():
    memory_plan.SETTINGS = TMP / "memory.json"
    memory_plan.SETTINGS.write_text('{"system_gb": 0, "context": {"a": 8192}, "chats": {"a": 4}}')      # an older file
    assert memory_plan.settings()["engine"] == {}
    s = memory_plan.save(model="a", engine="vllm"); assert s["engine"] == {"a": "vllm"} and s["chats"] == {"a": 4} and s["context"] == {"a": 8192}
    assert memory_plan.save(model="a", engine="auto")["engine"] == {}


def container():
    (TMP / "s.py").write_text(STAND_IN)
    real, v.problem, v.CACHE, v.NAME = v.command, v._look and (lambda fresh=False: ""), TMP / "cache", "local-llm-vllm-test"
    v.devices, v.CLOSE_WAIT = lambda card: [], 2         # the stand-in does not listen to the signal
    v.max_card.memory_free = lambda: 48 * GB

    def stand_in(*a):
        c = real(*a); i = c.index("--entrypoint=vllm")
        return c[:i] + [f"--volume={TMP / 's.py'}:/s.py:ro", "--entrypoint=python3", v.IMAGE, "/s.py"] + c[i + 2:]
    v.command = stand_in
    e = v.VllmEngine(qwen, "qwen3-8b", TMP / "log", 4)
    try:
        ask = lambda text, **k: list(e.chat({"messages": [{"role": "user", "content": text}], **k}))
        got = ask("hi"); assert got[:2] == [("text", "Hel"), ("text", "lo")], got
        assert got[2][1]["reason"] == "stop" and got[2][1]["usage"]["completion_tokens"] == 2 and got[2][1]["timings"]["prompt_ms"] > 0
        facts = json.loads(ask("facts", repeat_penalty=1.1, reasoning_format="auto", top_k=5)[0][1])
        assert facts["net"] == ["lo"] and not facts["wrote"] and facts["home"] in ([], ["ubuntu"]), facts
        a = facts["asked"]; assert a["repetition_penalty"] == 1.1 and a["model"] == "qwen3-8b" and a["top_k"] == 5 and "reasoning_format" not in a and "repeat_penalty" not in a
        assert "--max-num-seqs=4" in facts["args"] and oct(os.stat(e.box).st_mode)[-3:] == "700"
        assert e.count("a b c") == 3
        try: ask("bad"); raise AssertionError
        except v.Refused as exc: assert str(exc) == "too long"
        g = e.chat({"messages": [{"role": "user", "content": "forever"}]}); next(g); g.close()
        end = time.time() + 5
        while not (TMP / "cache/stopped").exists() and time.time() < end: time.sleep(0.05)
        assert (TMP / "cache/stopped").exists(), "a closed reply must stop the model"
        out = []; ts = [threading.Thread(target=lambda: out.append(ask("hi"))) for _ in range(4)]
        [t.start() for t in ts]; [t.join() for t in ts]; assert len(out) == 4 and e.alive()
        try: ask("dies"); raise AssertionError
        except (RuntimeError, OSError) as exc: assert "AssertionError" not in repr(exc)
        e.proc.wait(20); assert not e.alive()
    finally:
        e.close()
    assert not os.path.exists(e.box)
    e = v.VllmEngine(qwen, "qwen3-8b", TMP / "log", 2); t = time.time(); e.close()
    assert not e.alive() and not v._quiet("podman", "container", "exists", v.NAME), "nothing may be left"
    print(f"   closing took {time.time() - t:.1f}s")
    v.command = lambda *a: ["sh", "-c", "echo fine; echo 'RuntimeError: no card here'; exit 1"]
    try: v.VllmEngine(qwen, "q", TMP / "log", 2); raise AssertionError("must fail")
    except RuntimeError as exc: assert "no card here" in str(exc)


for test in (which_models, choosing, sizes, settings, container):
    if test is container and (why := v._look()):
        print(f"skipped container: {why}"); continue
    test(); print("ok", test.__name__)
