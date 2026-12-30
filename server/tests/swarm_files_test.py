"""Tries to break out of the swarm's folder. Run: python server/tests/swarm_files_test.py"""
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import swarm_files as sf                                          # noqa: E402

top = Path(tempfile.mkdtemp()); sf.BASE = top / "files"
secret = top / "secret.txt"; secret.write_text("SECRET")


def refused(do, *a):
    try:
        got = do(*a)
    except sf.Refused:
        return True
    raise AssertionError(f"not refused: {a} gave {str(got)[:200]}")


def write(path, text, f=None):
    f = f or box
    f.apply(f.prepare("write_file", {"path": path, "content": text}))


for bad in ("", ".", "..", "../x", "a/b", "/tmp", ".hidden", "x\n/y", "-rf", "a\x00b", "a" * 200):
    refused(sf.create, bad)
assert sf.create("My  project") == "My project" and sf.folders() == ["My project"]
refused(sf.Folder, "../files"); refused(sf.Folder, "nope"); refused(sf.Folder, sf.HISTORY)
box = sf.Folder("My project"); root = box.root

# Normal use
write("notes/plan.md", "one\ntwo"); assert (root / "notes/plan.md").read_text() == "one\ntwo\n"
assert box.listing() == "notes/plan.md (8 bytes)" and box.search("TWO") == "notes/plan.md:2: two" and box.search("zebra") == "Not found."
c = box.prepare("edit_file", {"path": "notes/plan.md", "old_text": "two", "new_text": "three"})
assert (root / "notes/plan.md").read_text() == "one\ntwo\n", "a prepared change writes nothing"
assert "-two" in c["diff"] and "+three" in c["diff"] and not c["new"]
box.apply(c); assert (root / "notes/plan.md").read_text() == "one\nthree\n"
kept = list((sf.BASE / sf.HISTORY / "My project").iterdir()); assert len(kept) == 1 and kept[0].read_text() == "one\ntwo\n"
refused(box.apply, c)                                             # the file is no longer the same
refused(box.prepare, "edit_file", {"path": "notes/plan.md", "old_text": "e", "new_text": "x"})
refused(box.prepare, "edit_file", {"path": "notes/plan.md", "old_text": "", "new_text": "x"})
refused(box.prepare, "edit_file", {"path": "none.md", "old_text": "a", "new_text": "x"})
refused(box.prepare, "write_file", {"path": "notes/plan.md", "content": "one\nthree"})
refused(box.prepare, "write_file", {"path": "x.md"}); refused(box.prepare, "write_file", {"path": "x.md", "content": "a\x00"})
refused(box.prepare, "write_file", {"path": "x.md", "content": "a" * 500_000})
new = box.prepare("write_file", {"path": "late.md", "content": "mine"}); (root / "late.md").write_text("theirs"); refused(box.apply, new)
assert (root / "late.md").read_text() == "theirs"
assert (root / "notes/plan.md").stat().st_mode & 0o111 == 0, "nothing is made to run"
(root / "long.txt").write_text("\n".join(f"line {i}" for i in range(1, 1001)))
part = box.read("long.txt", 1, 300); at = int(part.split("first_line ")[1].split(".")[0]); assert "line 1\n" in part and box.read("long.txt", at, 300).startswith(f"line {at}\n")
assert len(box.read("long.txt", 1, 300)) < 400; refused(box.read, "long.txt", 5000, 300); assert box.read("./long.txt", 1000, 300) == "line 1000"
(root / "wide.txt").write_text("x" * 9999); assert len(box.read("wide.txt", 1, 300)) < 330
(root / "empty.txt").write_text(""); assert box.read("empty.txt", 1, 300) == ""
(root / "bin.dat").write_bytes(b"\x00\x01"); refused(box.read, "bin.dat", 1, 300); refused(box.prepare, "write_file", {"path": "bin.dat", "content": "x"})
(root / "latin.txt").write_bytes(b"caf\xe9"); refused(box.prepare, "write_file", {"path": "latin.txt", "content": "x"})

c = box.prepare("write_file", {"path": "bidi.txt", "content": "a\u202eb\x1b[2Kc\td"}); assert c["diff"] == "a<U+202E>b<U+001B>[2Kc\td\n" and "\u202e".encode() in c["after"]
refused(box.prepare, "write_file", {"path": "a\u202eb.py", "content": "x"}); refused(box.prepare, "write_file", {"path": "x.py", "content": "\ud800"})

(root / "win.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n"); c = box.prepare("edit_file", {"path": "win.txt", "old_text": "one\ntwo", "new_text": "1\n2"}); box.apply(c)
assert (root / "win.txt").read_bytes() == b"1\r\n2\r\nthree\r\n" and "U+000D" not in c["diff"], "Windows line ends stay"

# Ways out
(root / ".env").write_text("KEY"); (root / ".git").mkdir(); (root / ".git/config").write_text("KEY")
os.symlink(secret, root / "link.txt"); os.symlink(top, root / "linkdir"); os.link(secret, root / "hard.txt"); os.mkfifo(root / "pipe")
os.symlink("/nonexistent/new", root / "dangling")
for p in ("../secret.txt", "../../secret.txt", "notes/../../secret.txt", str(secret), "/etc/passwd", "link.txt", "linkdir/secret.txt", "hard.txt", ".env",
          ".git/config", "notes/./plan.md", "notes//plan.md", "..", ".", "", None, 5.5, "a\x00b", "a\nb", "..\\secret.txt", "notes", "pipe", "~/.bashrc",
          "linkdir/files/My project/long.txt", "dangling", "x" * 300 + "/" + "y" * 200, "linkdir", "notes/ ", " /etc/passwd", "%2e%2e/secret.txt"):
    refused(box.read, p, 1, 300)
for p in ("../new.txt", "/tmp/new.txt", "link.txt", "linkdir/new.txt", "hard.txt", ".bashrc", ".git/hooks/pre-commit", "notes/.x", "dangling", "notes", "pipe",
          "linkdir/deep/new.txt", "long.txt/new.txt"):
    refused(write, p, "gotcha")
assert secret.read_text() == "SECRET" and sorted(p.name for p in top.iterdir()) == ["files", "secret.txt"], "something was written outside"
seen = box.listing(); assert not any(x in seen for x in ("link", "dangling", ".env", ".git", "pipe", "secret")), seen
assert "SECRET" not in box.search("secret") and "KEY" not in box.search("key")
handles = len(os.listdir('/proc/self/fd'))
for p in ("notes", "pipe", "link.txt", "linkdir/x", "none/x", "long.txt/x", "long.txt") * 20:
    try:
        box.read(p, 1, 300)
    except sf.Refused:
        pass
assert len(os.listdir('/proc/self/fd')) == handles, "files stay open"
# A folder replaced by a link between the approval and the writing
c = box.prepare("write_file", {"path": "swap/new.txt", "content": "gotcha"}); (top / "out").mkdir(); os.symlink(top / "out", root / "swap")
refused(box.apply, c); assert not list((top / "out").iterdir())
# The folder itself is a link
os.symlink(top / "out", sf.BASE / "Trick"); assert "Trick" not in sf.folders(); refused(sf.Folder, "Trick")
assert not [p for p in root.rglob("*.tmp")]

# The calculator
for text, out in (("3*20 + 150 + 4*80", "530"), ("(1+2)*3", "9"), ("0.1+0.2", "0.3"), ("sum(1, 2.5)", "3.5"), ("sum([1,2])", "3"), ("round(1304/48, 2)", "27.17"), ("2**10", "1024"),
                  ("-5 // 2", "-3"), ("3 \u00d7 4", "12"), ("7 % 4", "3"), ("max(1, 5)", "5"), ("10/4", "2.5")):
    assert sf.calculate(text).endswith(f" = {out}"), (text, sf.calculate(text))
t0 = time.time()
for text in ("", None, "__import__('os').system('id')", "open('/etc/passwd').read()", "a+1", "1/0", "9**9**9", "10**201", "9999999**2", "(1).__class__", "'a'*99", "[1]*9", "1 if 1 else 2",
             "lambda: 1", "round(1, ndigits=2)", "1,000 + 5", "sum()+min()", "2**0.5**-900", "(-8)**0.5", "True+1", "1e308*10", "(" * 500 + "1" + ")" * 500, "-" * 1900 + "1", "20 lamps", "1;2", "round(1, 'x')", "1e999"):
    refused(sf.calculate, text)
assert time.time() - t0 < 2

# Approvals
a, stop = sf.Approvals(), threading.Event(); k = a.new(); assert not a.answer("guess", True)
threading.Timer(0.1, lambda: a.answer(k, True, " fine ")).start(); assert a.wait(k, stop) == (True, "fine") and not a.answer(k, True)
k = a.new(); assert a.answer(k, "yes") and not a.answer(k, True) and a.wait(k, stop) == (False, ""), "only a real yes counts, and only the first answer"
k = a.new(); threading.Timer(0.1, stop.set).start(); t0 = time.time(); assert a.wait(k, stop) is None and time.time() - t0 < 1 and not a.answer(k, True)
k = a.new(); a.answer(k, True); assert a.wait(k, stop) is None, "an approval after Stop does not count"
print("all passed")
