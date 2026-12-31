"""Files whose number format the engine cannot read. Run: python server/tests/gguf_file_test.py"""
import http.server
import io
import os
import struct
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace as NS

os.environ["GGUF_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catalog                                                    # noqa: E402
import gguf_engine                                                # noqa: E402
import gguf_file as g                                             # noqa: E402

text = lambda s: struct.pack("<Q", len(s)) + s.encode()           # noqa: E731


def make(types, words=1000):
    meta = [text("general.architecture") + struct.pack("<I", 8) + text("qwen35"), text("qwen35.context_length") + struct.pack("<II", 4, 4096),
            text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, words) + b"".join(text(f"w{i}") for i in range(words)),
            text("some.numbers") + struct.pack("<IIQ", 9, 5, 3) + struct.pack("<3i", 1, 2, 3)]
    tensors = [text(f"t{i}") + struct.pack("<IQQIQ", 2, 8, 8, t, 0) for i, t in enumerate(types)]
    return b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(meta + tensors) + b"\0" * 4000000


known = g.formats()
assert known[42] == "Q2_0" and known[0] == "F32" and 143 not in known and "COUNT" not in known.values()
meta, used = g.read(io.BytesIO(make([0, 42, 143])))
assert meta["qwen35.context_length"] == 4096 and used == {0, 42, 143} and g.unknown(used) == [143] and g.unknown({0, 42}) == []

for file, odd in {"Ternary-Bonsai-2.5-27B-PTQ1_0.gguf": "PTQ1_0", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf": "PTQ1_0", "X-PQ2_0.gguf": "PQ2_0", "llama-Q4_0_4_8.gguf": "Q4_0_4_8",
                  "Ternary-Bonsai-2.5-27B-Q2_0.gguf": None, "Qwen3-8B-Q4_K_M.gguf": None, "a-UD-IQ2_XXS.gguf": None, "bitnet-TQ1_0.gguf": None, "a-UD-Q4_K_XL-00001-of-00002.gguf": None,
                  "a-MXFP4_MOE.gguf": None, "b-BF16.gguf": None, "model-awq-Q4_K_M.gguf": None, "Q4_K_M/QwQ-32B-Q4_K_M.gguf": None, "a.i1-IQ3_M.gguf": None, "b-Q4_0.gguf": None}.items():
    assert g.odd_name(file) == odd, (file, g.odd_name(file))

# In the list: the odd version cannot be chosen, the others can. The reason is not "too large".
GB = 10 ** 9
hub = lambda *names: NS(id="a/B-GGUF", tags=["gguf"], gguf={"architecture": "qwen35", "total": 8 * GB}, config={}, downloads=1, gated=False, created_at=None,       # noqa: E731
                        siblings=[NS(rfilename=n, size=s * GB) for n, s in names])
r = catalog.describe(hub(("B-PTQ1_0.gguf", 6), ("B-Q2_0.gguf", 7)), 48 * GB, 99 * GB, {})
assert [(v["odd"], bool(v["problem"])) for v in r["versions"]] == [(True, True), (False, False)] and r["problem"] is None, r
r = catalog.describe(hub(("B-PTQ1_0.gguf", 6)), 48 * GB, 99 * GB, {}); assert "PTQ1_0" in r["problem"] and "cannot read" in r["problem"]

# On the disk: said at once, before the engine starts. The name does not matter.
folder = gguf_engine.GGUF_DIR
for name, types in {"plain-name.gguf": [0, 143], "two-Q4_K_M-00001-of-00002.gguf": [0], "two-Q4_K_M-00002-of-00002.gguf": [77], "good-Q2_0.gguf": [0, 42]}.items():
    (folder / name).write_bytes(make(types))
(folder / "broken.gguf").write_bytes(make([0, 42])[:300])
tell = lambda n: gguf_engine.describe(gguf_engine.discover()[n])  # noqa: E731
assert "number 143" in tell("plain-name")["problem"] and "number 77" in tell("two-q4_k_m")["problem"]
assert tell("good-q2_0")["problem"] is None and tell("good-q2_0")["context"] == 4096 and tell("broken")["problem"] is None
try:
    gguf_engine.Engine(folder / "plain-name.gguf", folder / "log")
    raise SystemExit("an engine was started")
except RuntimeError as exc:
    assert "cannot read" in str(exc)

# On the internet: only the start of the file is fetched.
data, sent = make([0, 143], 200000), []


class Site(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(data) + 10 ** 9))
        self.end_headers()
        try:
            for i in range(10 ** 4):
                self.wfile.write(data[i << 16:(i + 1) << 16] or b"\0" * 65536)
                sent.append(65536)
        except OSError:
            pass


site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
threading.Thread(target=site.serve_forever, daemon=True).start()
assert g.remote(f"http://127.0.0.1:{site.server_port}/x", {}) == {0, 143} and sum(sent) < 60 * 1024 ** 2, sum(sent)
print("all passed")
