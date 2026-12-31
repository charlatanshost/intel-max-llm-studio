"""Folders of documents: finding, reading and forgetting. Needs no model and no card. Run: python server/tests/documents_test.py"""
import json
import os
import stat
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ["CHATS_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import attachments                                                # noqa: E402
import documents as d                                             # noqa: E402
import meaning                                                    # noqa: E402
import web                                                        # noqa: E402
import numpy as np                                                # noqa: E402

count = lambda t: len(t) // 4


def fails(kind, f, *a, say=""):
    try:
        f(*a)
    except kind as exc:
        assert say in str(exc), exc
        return
    raise AssertionError(f"{a} was not refused")


# Splitting: nothing is lost, nothing is too long, pages are counted, also empty ones.
long = "\n\n".join(f"Paragraph {i}. " + "Some words here. " * (i % 40) for i in range(200)) + "\n" + "x" * 5000
parts = d.split(long)
assert all(len(t) <= d.SIZE for _, t in parts) and all(p == 0 for p, _ in parts)
assert "".join("".join(t for _, t in parts).split()) == "".join(long.split())
assert d.split("\fTwo\f\fFour\f") == [(2, "Two"), (4, "Four")] and d.split("") == [] == d.split(" \n\n ")
assert attachments.text_of("a.txt", b"\x0cSecond page\n") == "\x0cSecond page"

# Folders
fails(web.Failed, d.create, "  ")
one = d.create("  My   papers ")
F = one["id"]
assert one["name"] == "My papers" and one["files"] == 0
path = d._folder() / f"{F}.db"
assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(path.parent.stat().st_mode) == 0o700
for bad in ("../x", "", "0" * 16, F + "/", F.upper() + "g"):
    fails(d.Unknown, d.about, bad)
d.add(F, "lease.pdf", 10, 1, "The rent is 900 euros a month.\fThe tenant may keep one cat.\f")
d.add(F, "sub/manual_v2.md", 20, 1, "# Pump\n\nThe pump must be oiled every 300 hours.\n\n" + "Filler text about nothing. " * 400 + "\n\nThe valve closes clockwise.")
d.add(F, "scan.pdf", 30, 1, "", "It holds only pictures of text")
x = d.about(F)
assert x | {"characters": 0} == {"id": F, "name": "My papers", "files": 2, "unreadable": 1, "characters": 0, "parts": x["parts"], "ready": 0} and x["parts"] > 3
assert [f["name"] for f in d.files(F)] == ["lease.pdf", "scan.pdf", "sub/manual_v2.md"] and d.listing()[0]["id"] == F
top = lambda q: (d.search(F, q) or [{"name": None, "page": None}])[0]
assert (top("How many cats can I have?")["name"], top("cats")["page"]) == ("lease.pdf", 2)
assert "oiled" in top("oil the pumps")["text"] and "valve" in top("Which way does the valve close")["text"]
assert top("manual")["name"] == "sub/manual_v2.md" and not d.search(F, "zebra") and not d.search(F, "?!") and d.search(F, "the")
for odd in ('"', "a AND OR NOT (", "x* NEAR(", "'; drop table file; --", "name:rent"):
    d.search(F, odd)
# Replacing and removing leave no old words behind.
d.add(F, "lease.pdf", 11, 2, "The rent is 950 euros.")
assert not d.search(F, "tenant") and "950" in top("rent")["text"] and d.about(F)["files"] == 2
d.remove(F, ["lease.pdf", "not there"])
assert not d.search(F, "rent") and d.about(F)["files"] == 1
d.add(F, "lease.pdf", 10, 1, "The rent is 900 euros a month.\fThe tenant may keep one cat.\f")

# What a reply sees
r = d.Reader(F, count, 16384)
m = [{"role": "system", "content": "Be kind."}, {"role": "user", "content": "How many cats?"}]
first = r.begin(m)
assert first[0]["n"] == 1 and first[0]["page"] == 2 and "[1] lease.pdf, page 2, part 2 of 2\nThe tenant" in m[1]["content"] and m[1]["content"].endswith("How many cats?")
assert m[0]["content"].startswith("Be kind.") and "My papers" in m[0]["content"] and "scan.pdf" not in m[0]["content"]
text, shown = r.use("search_documents", {"words": "rent"}, 2000)
assert shown[0]["n"] == 2 and r.use("search_documents", {"words": "cat"}, 2000)[1][0]["n"] == 1
text, shown = r.use("read_document", {"name": "MANUAL", "part": 2}, 900)
assert shown[0]["part"] == 2 and "It goes on at part" in text and count(text) <= 900, text[-200:]
fails(web.Failed, r.use, "read_document", {"name": "nope"}, 900, say="no document")
fails(web.Failed, r.use, "read_document", {"name": ""}, 900, say="no document")
fails(web.Failed, r.use, "read_document", {"name": "lease.pdf", "part": 9}, 900, say="only 2 parts")
assert "lease.pdf (2 parts)" in r.use("list_documents", {}, 900)[0] and "manual" not in r.use("list_documents", {"containing": "lease"}, 900)[0]
assert "Nothing" in r.use("search_documents", {"words": "zebra"}, 900)[0]
# Numbers stay in step when not everything fits.
r = d.Reader(F, count, 16384)
_, a = r.use("read_document", {"name": "manual"}, 800)
_, b = r.use("read_document", {"name": "manual", "part": a[-1]["part"] + 1}, 800)
assert [x["n"] for x in a + b] == list(range(1, len(a + b) + 1)), [x["n"] for x in a + b]
# A follow-up that says little is looked up with the question before it. Pictures stay.
m = [{"role": "user", "content": "What about the cat?"}, {"role": "assistant", "content": "One."}, {"role": "user", "content": [{"type": "image_url"}, {"type": "text", "text": "And why?"}]}]
assert d.Reader(F, count, 16384, False).begin(m)[0]["file"] == "lease.pdf" and m[3]["content"][1:] == [{"type": "image_url"}, {"type": "text", "text": "And why?"}]

# The whole loop, with a made-up model
bodies = []


def ask(body):
    bodies.append(json.loads(json.dumps(body)))
    if len(bodies) == 1:
        yield "delta", {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "search_documents", "arguments": '{"words": "valve"}'}}]}
    else:
        yield "text", "Clockwise [2]"
    yield "done", {"reason": "stop", "usage": {"total_tokens": 900}}


out = list(web.converse({"messages": [{"role": "user", "content": "cat"}]}, ask, count, 16384, look=d.Reader(F, count, 16384)))
steps = [v for k, v in out if k == "web" and "state" in v]
assert [(s["id"], s["kind"], s["what"], s["state"]) for s in steps] == [(0, "search", "", "done"), (1, "search", "valve", "running"), (1, "search", "valve", "done")], steps
assert "valve closes" in bodies[1]["messages"][-1]["content"] and bodies[0]["tools"][0]["function"]["name"] == "search_documents"

# Many files from several threads, and speed
G = d.create("Many")["id"]
t0 = time.time()
jobs = [threading.Thread(target=lambda k=k: [d.add(G, f"f{k}-{i}.txt", 1, 1, f"Item {k * 100 + i} code{k * 100 + i}\n\n" + "common words of a text " * 60) for i in range(50)]) for k in range(4)]
[j.start() for j in jobs]; [j.join() for j in jobs]
took, t0 = time.time() - t0, time.time()
assert d.about(G)["files"] == 200 and d.search(G, "code317")[0]["name"] == "f3-17.txt"
print(f"200 files in {took:.1f}s, search {1000 * (time.time() - t0):.0f} ms")
d.delete(G)
fails(d.Unknown, d.about, G)
assert not (d._folder() / f"{G}.db").exists() and d.about(F)["files"] == 2


# By meaning, with a made-up model: one number per idea, whatever the word for it.
class Pretend:
    ideas = [("cat", "pet", "animal"), ("rent", "price", "cost"), ("oil", "grease"), ("valve", "tap")]
    broken, during = False, None

    def _one(self, text):
        v = np.array([sum(w in text.lower() for w in i) for i in self.ideas] + [0.1] + [0] * (meaning.LENGTH - 5), np.float32)
        return v / np.linalg.norm(v)

    def passages(self, texts):
        if self.during:
            self.during, f = None, self.during
            f()
        return np.array([self._one(t) for _, t in texts])

    def question(self, text):
        if self.broken:
            raise meaning.Unavailable("it broke")
        return self._one(text)

    def log(self, kind, text):
        said.append(text)


said = []
assert d.about(F)["ready"] == 0 and not d.search(F, "animals")
d.helper = Pretend()
assert not d.search(F, "animals")               # nothing prepared yet
n = 0
while k := d.prepare(F):
    n += k
a = d.about(F)
assert n == a["parts"] == a["ready"] > 2, (n, a)
assert "cat" in top("animals")["text"] and "900 euros" in top("what does it cost")["text"] and "oiled" in top("grease")["text"]
assert "cat" in top("cat")["text"] and len(d.search(F, "animals")) <= d.FIRST
ids = [r["id"] for r in d.search(F, "cat rent valve")]
assert len(ids) == len(set(ids))
d.helper.broken = True                          # then the words do it alone
assert "cat" in top("cat")["text"] and not d.search(F, "animals") and "words only" in said[0]
d.helper.broken = False
# Replacing a file forgets its numbers, and numbers that arrive for a passage that changed meanwhile are not kept.
d.add(F, "lease.pdf", 12, 3, "You may keep a dog.")
assert d.about(F)["ready"] == a["ready"] - 2
d.helper.during = lambda: d.add(F, "lease.pdf", 13, 4, "Nothing about that.")
d.prepare(F)
assert d.about(F)["ready"] == d.about(F)["parts"] - 1 and d.prepare(F) == 1 and d.prepare(F) == 0
# A folder made before this existed gets the table when it is opened.
with d._open(F) as db:
    db.execute(f"drop table {d.NEAR}")
assert d.about(F)["ready"] == 0 and d.search(F, "valve") and d.prepare(F) == d.about(F)["parts"]
d.remove(F, [f["name"] for f in d.files(F)])
assert (d.about(F)["ready"], d.about(F)["parts"], d.search(F, "valve")) == (0, 0, [])
print("all passed")
