"""Pausing, continuing and cancelling downloads, from a made-up Hugging Face that also misbehaves.
Run: python server/tests/downloads_test.py"""
import hashlib, json, os, random, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import downloads as dl

dl.PIECE, dl.WAITS, dl.SPARE = 100_000, (0.05, 0.05, 0.05), 0
random.seed(1); BIG = random.randbytes(2_345_678); FILES = {"sub/big.bin": BIG, "config.json": b'{"a": 1}', "empty.txt": b""}
way = {"slow": 0, "bad": None, "left": 0}; served = []


class Hub(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        name = self.path[1:]; data = FILES[name]; r = self.headers.get("Range"); a, b = map(int, r[6:].split("-")) if r else (0, len(data) - 1)
        body, code = data[a:b + 1], 206 if r else 200
        bad = way["bad"] if name == "sub/big.bin" and way["left"] > 0 else None
        way["left"] -= bool(bad)
        if bad == "500": body, code = b"no", 500
        if bad == "404": body, code = b"no", 404
        if bad == "damage": body = bytes(len(body))
        if bad == "all": body, code = data, 200
        time.sleep(way["slow"])
        self.send_response(code); self.send_header("Content-Length", str(len(body)))
        if code == 206: self.send_header("Content-Range", f"bytes {a + (bad == 'other')}-{b + (bad == 'other')}/{len(data)}")
        self.end_headers()
        try:
            self.wfile.write(body[:len(body) // 2] if bad == "cut" else body)
            if bad == "cut": self.close_connection = True; self.connection.close()
            elif code == 206: served.append(a)
        except OSError: pass


ThreadingHTTPServer.handle_error = lambda *a: None         # cut connections are part of the test
web = ThreadingHTTPServer(("127.0.0.1", 0), Hub); threading.Thread(target=web.serve_forever, daemon=True).start()
def listed(repo, wanted=None, skip=()):
    if repo == "a/none": return "r1", [{"name": "x.bin", "size": 1, "git": "0"}]
    return "r1", [{"name": n, "size": len(d), **({"sha256": hashlib.sha256(d).hexdigest()} if n.endswith("bin") else {"git": hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()})} for n, d in FILES.items()]
dl.look_up = listed; dl._address = lambda repo, name, rev: (f"http://127.0.0.1:{web.server_port}/{name}", {})
root = Path(tempfile.mkdtemp()); events = []
def finish(d): (d.folder / dl.NOTE).unlink()
new = lambda: dl.Downloads(lambda k, t: events.append(t))
def wait(d, *states, most=20):
    t = time.time()
    while d.status not in states:
        assert time.time() - t < most, (d.status, d.error); time.sleep(0.01)
def right(folder): return all((folder / n).read_bytes() == b for n, b in FILES.items()) and not list(folder.rglob("*.part")) and not (folder / dl.NOTE).exists()
def fails(f, *a):
    try: f(*a)
    except dl.Failed as e: return str(e)
    raise AssertionError("should fail")


# A plain download.
q = new(); d = q.add(root / "one", {"key": "a/one", "repo": "a/one", "needs": "config.json"}, finish); wait(d, "done", "error"); assert d.status == "done" and right(root / "one"), d.error
assert d.facts()["percent"] == 100 and "cannot be" in fails(q.act, "a/one", "continue") and "already finished" in fails(q.act, "a/one", "cancel") and right(root / "one")

# Deleted afterwards, it can be downloaded again.
import shutil; shutil.rmtree(root / "one"); d = q.add(root / "one", {"key": "a/one", "repo": "a/one"}, finish); wait(d, "done", "error"); assert right(root / "one"), d.error

# Pause, then go on: only what is missing is fetched again, also by a new server.
way["slow"] = 0.1; served.clear(); q = new(); d = q.add(root / "two", {"key": "a/two", "repo": "a/two"}, finish)
while d.have() < 800_000: time.sleep(0.01)
assert "already downloading" in fails(q.add, root / "two", {"key": "a/two", "repo": "a/two"}, finish)
assert "speed" in d.facts() or d.facts()["status"] == "downloading"
q.act("a/two", "pause"); kept = d.have(); assert d.status == "paused" and 800_000 <= kept < len(BIG) and d.facts()["can_continue"] and d.facts()["downloaded"] == kept
n = len(served); time.sleep(0.3); assert len(served) == n, "nothing goes on in the background"
q = new(); q.find(root, finish); assert list(q.all) == ["a/two"], "the finished one is not listed"
d = q.all["a/two"]; assert d.status == "paused" and d.have() == kept
served.clear(); way["slow"] = 0; q.act("a/two", "continue"); wait(d, "done", "error"); assert right(root / "two"), d.error
assert len(served) * dl.PIECE <= len(BIG) - kept + 2 * dl.PIECE, (len(served), kept)

# After a crash a piece may be on the disk but not noted, or the unfinished file may be gone.
way["slow"] = 0.1; q = new(); d = q.add(root / "crash", {"key": "c", "repo": "a/c"}, finish)
while d.have() < 500_000: time.sleep(0.01)
q.act("c", "pause"); (root / "crash/sub/big.bin.part").unlink(); way["slow"] = 0
q = new(); q.find(root, finish); q.act("c", "continue"); wait(q.all["c"], "done", "error"); assert right(root / "crash")

# A bad connection is tried again; what cannot work says why and can be continued.
for bad, times in (("cut", 5), ("500", 5), ("other", 3), ("all", 3)):
    way.update(bad=bad, left=times); q = new(); d = q.add(root / bad, {"key": bad, "repo": "a/b"}, finish); wait(d, "done", "error"); assert d.status == "done" and right(root / bad), (bad, d.error)
way.update(bad="500", left=10 ** 6); q = new(); d = q.add(root / "down", {"key": "down", "repo": "a/b"}, finish); wait(d, "error"); assert "error 500" in d.error and d.facts()["downloaded"] >= 0
way["left"] = 0; q.act("down", "continue"); wait(d, "done", "error"); assert right(root / "down") and "error" not in d.facts()
way.update(bad="404", left=99); q = new(); d = q.add(root / "gone", {"key": "gone", "repo": "a/b"}, finish); wait(d, "error"); assert "no longer has sub/big.bin" in d.error
way.update(bad="damage", left=1); q.act("gone", "continue"); wait(d, "error"); assert "damaged" in d.error and not (root / "gone/sub/big.bin").exists()
q.act("gone", "continue"); wait(d, "done", "error"); assert right(root / "gone")

# Cancelling removes the folder, also while it runs, and never one that is not ours.
way["slow"] = 0.1; q = new(); d = q.add(root / "bye", {"key": "bye", "repo": "a/b"}, finish)
while d.have() < 300_000: time.sleep(0.01)
q.act("bye", "cancel"); assert not (root / "bye").exists() and not q.all and "no such" in fails(q.act, "bye", "pause"); way["slow"] = 0
(root / "mine").mkdir(); (root / "mine/file").write_text("x"); dl.Download(root / "mine", {"key": "m", "repo": "m"}, finish).cancel(); assert (root / "mine/file").exists()

# A repo that cannot be used, a full disk, and notes that point outside their folder.
q = new(); d = q.add(root / "none", {"key": "none", "repo": "a/none", "needs": "config.json"}, finish); wait(d, "error"); assert "no config.json" in d.error
q.act("none", "continue"); wait(d, "error"); assert "no config.json" in d.error, "checked again"
q.act("none", "cancel"); assert not (root / "none").exists()
dl.SPARE = 10 ** 18; q = new(); d = q.add(root / "full", {"key": "full", "repo": "a/b"}, finish); wait(d, "error"); assert "free disk space" in d.error; q.act("full", "cancel"); dl.SPARE = 0
for name in ("../x", "/etc/x", "a/../../x", "a//b", "", ".incomplete", "a\\b", "a\nb"): assert not dl._safe(name), name
(root / "evil").mkdir(); (root / "evil" / dl.NOTE).write_text(json.dumps({"key": "e", "repo": "e", "revision": "r", "files": [{"name": "../../x", "size": 1, "git": "0"}]}))
(root / "old").mkdir(); (root / "old" / dl.NOTE).touch()
q = new(); q.find(root, finish); assert not q.all

# The waiting list: one at a time, in order, and each end starts the next one.
def order(q): return [(f["repo"], f["status"], f.get("place")) for f in q.listing()]
def put(q, name, **more): return q.add(root / ("w" + name), {"key": name, "repo": "a/" + name, **more}, finish)
def until(f, most=20):
    t = time.time()
    while not f(): assert time.time() - t < most, order(q); time.sleep(0.005)
way["slow"] = 0.05; q = new(); a, b, c, e = (put(q, n) for n in "abce")
assert order(q) == [("a", "downloading", None), ("b", "waiting", 1), ("c", "waiting", 2), ("e", "waiting", 3)] or a.status == "starting", order(q)
assert "already waiting" in fails(put, q, "b") and "already waiting" in fails(q.act, "b", "continue") and "not waiting" in fails(q.act, "a", "first")
assert "same file name" in fails(q.add, root / "wb", {"key": "other", "repo": "x/b"}, finish)
q.act("e", "first"); assert [k for k, *_ in order(q)] == ["a", "e", "b", "c"]
q.act("b", "pause"); assert [(k, p) for k, _, p in order(q)] == [("a", None), ("e", 1), ("c", 2), ("b", None)] and b.status == "paused" and "turn" not in dl._read_note(root / "wb")
most_running = 0
def watch():
    global most_running
    while c.status != "done": most_running = max(most_running, sum(d.status in dl.RUNNING for d in list(q.all.values()))); time.sleep(0.001)
w = threading.Thread(target=watch, daemon=True); w.start()
q.act("a", "pause"); until(lambda: e.status in dl.RUNNING); assert a.status == "paused"         # a pause lets the next one go
q.act("a", "continue"); assert a.status == "waiting" and order(q)[-2][0] == "a", order(q)
wait(e, "done"); q.act("c", "pause") if c.status == "waiting" else None; way["slow"] = 0
if c.status == "paused": q.act("c", "continue")
wait(a, "done"); wait(c, "done"); w.join(5); assert most_running == 1 and right(root / "wa") and right(root / "wc") and right(root / "we") and b.status == "paused"
# A failed or cancelled one does not hold up the others.
way["slow"] = 0.05; q = new(); a, b, c = q.add(root / "q1", {"key": "a", "repo": "a/none", "needs": "config.json"}, finish), put(q, "f"), put(q, "g")
until(lambda: b.status in dl.RUNNING); assert a.status == "error"
q.act("f", "cancel"); until(lambda: c.status in dl.RUNNING); assert not (root / "wf").exists(); q.act("a", "cancel")
d = put(q, "h"); q.act("h", "cancel"); assert not (root / "wh").exists() and "h" not in q.all
# Too much for the disk together is said at once, and not when its turn comes.
assert "before it" in fails(lambda: put(q, "i", size=10 ** 18)) and not (root / "wi").exists() and "i" not in q.all
# After a restart the list is there in the same order, and nothing starts by itself.
put(q, "j"); put(q, "k"); q.act("k", "first"); [x._stop.set() for x in q.all.values()]; q._next = lambda: None; wait(c, "paused")
q = new(); q.find(root, finish); assert [(k, s) for k, s, _ in order(q)][:3] == [("k", "waiting"), ("j", "waiting"), ("b", "paused")] and not q.running(), order(q)
way["slow"] = 0; time.sleep(0.1); assert not q.running(); q.act("g", "continue"); wait(q.all["j"], "done"); assert all(q.all[k].status == "done" for k in "gkj") and right(root / "wk")
assert q.all["b"].status == "paused"
print("all passed")
