"""Saved chats and attached files. Run: python server/tests/chats_test.py"""
import io, os, stat, subprocess, sys, tempfile, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import attachments
import chats


def fails(kind, f, *a):
    try:
        f(*a)
    except kind as exc:
        return str(exc) or True
    raise AssertionError(f"{f.__name__}{a!r:.80} should fail")


with tempfile.TemporaryDirectory() as tmp:
    chats.FOLDER = Path(tmp) / "chats"
    body = {"title": "Hello", "messages": [{"role": "user", "content": "héllo"}]}
    assert chats.listing() == [] and chats.load("abcdef1") is None
    assert chats.save("abcdef1", body, 0) == 1 and chats.save("abcdef1", {**body, "title": "Two"}, 1) == 2
    fails(chats.Conflict, chats.save, "abcdef1", body, 1)
    fails(chats.Conflict, chats.save, "abcdef2", body, 3)               # deleted elsewhere
    assert chats.load("abcdef1")["messages"] == body["messages"]
    assert [(c["title"], c["rev"]) for c in chats.listing()] == [("Two", 2)]
    for bad in ("../secret", "code", "ABCDEF1", "a/b/c/d", "abcdef1\n", ""):
        fails(ValueError, chats.load, bad)
    mode = lambda p: stat.S_IMODE(os.stat(p).st_mode)
    assert mode(chats.FOLDER) == 0o700 and mode(chats.FOLDER / "abcdef1.json") == 0o600
    (chats.FOLDER / "broken1.json").write_text("{")
    assert len(chats.listing()) == 1
    chats.delete("abcdef1"); chats.delete("abcdef1")
    assert chats.listing() == []
    # Swarm runs are kept apart from chats, with the same protection.
    run = {"title": "Job", "about": {"workers": 3}, "tasks": [], "agents": {}}
    assert chats.save("abcdef1", run, 0, chats.RUNS) == 1 and chats.listing() == [] and chats.load("abcdef1") is None
    (r,) = chats.listing(chats.RUNS); assert r["about"] == {"workers": 3} and "tasks" not in r
    chats.save("abcdef1", body, 0); chats.delete("abcdef1"); assert len(chats.listing(chats.RUNS)) == 1 and chats.load("abcdef1", chats.RUNS)["agents"] == {}
    fails(chats.Conflict, chats.save, "abcdef1", run, 0, chats.RUNS); fails(ValueError, chats.load, "../abcdef1", chats.RUNS)
    assert mode(chats.FOLDER / "swarm") == 0o700 and mode(chats.FOLDER / "swarm/abcdef1.json") == 0o600
    chats.delete("abcdef1", chats.RUNS); assert chats.listing(chats.RUNS) == []
    # Search: every word, in any case, anywhere in the chat. Thoughts are left out.
    say = lambda *t: [{"role": r, "content": c} for r, c in zip(("user", "assistant") * 9, t)]
    chats.save("search1", {"title": "Bread", "messages": say("How long does RYE\nflour rest?", "<think>secret plan</think>About 40 (forty) minutes. " + "x " * 99 + "Then bake.")}, 0)
    chats.save("search2", {"title": "Notes", "messages": [{"role": "user", "content": "", "files": [{"name": "bill.txt", "text": "Rye total 9.50"}]}]}, 0)
    chats.save("search3", {"title": "Odd", "messages": ["not a message"]}, 0); chats.save("search3", run, 0, chats.RUNS)
    ids = lambda t: [c["id"] for c in chats.search(t)]
    assert ids("rye") == ["search2", "search1"] and ids("bake RYE bread") == ["search1"] and ids("rye pasta") == []
    assert ids("secret") == ids("  ") == ids(".*") == ids("job") == [] and ids("(forty)") == ["search1"] and ids("9.50 BILL") == ["search2"]
    assert chats.search("rye flour")[0]["text"] == "How long does RYE flour rest?" and chats.search("bread")[0]["text"] == ""
    assert chats.search("bake")[0]["text"].startswith("…x x") and chats.search("bake")[0]["text"].endswith("Then bake.")
    code = chats.code()
    assert code == chats.code() and len(code) == 14 and mode(chats.FOLDER / "code") == 0o600
    assert chats.allowed("127.0.0.1", "localhost", "") and chats.allowed("192.168.1.5", "box", f" {code.upper()} ")
    assert not chats.allowed("192.168.1.5", "localhost", "") and not chats.allowed("192.168.1.5", "box", "é")
    assert not chats.allowed("127.0.0.1", "evil.example", "")           # another site's name for this computer

read = attachments.text_of
assert read("a.py", b"x = 1\r\ny = 2\n") == "x = 1\ny = 2"
assert read("a.txt", "naïve".encode("utf-16")) == read("a.txt", "naïve".encode("cp1252")) == read("a", "\ufeffnaïve".encode()) == "naïve"
assert "not a text file" in fails(attachments.Unreadable, read, "a.png", b"\x89PNG\x00\x00")
assert "no text" in fails(attachments.Unreadable, read, "a.txt", b" \n")
assert "damaged" in fails(attachments.Unreadable, read, "a.docx", b"PK nope")


def docx(xml):
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("word/document.xml", xml)
    return f.getvalue()


ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
assert read("a.docx", docx(f'<w:document {ns}><w:p><w:r><w:t>One</w:t><w:tab/><w:t>two</w:t></w:r></w:p><w:p><w:r><w:t>Three</w:t></w:r></w:p></w:document>')) == "One\ttwo\nThree"
assert "damaged" in fails(attachments.Unreadable, read, "a.docx", docx(f'<!DOCTYPE x [<!ENTITY a "b">]><w:document {ns}/>'))


def pdf(text):
    stream = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET".encode() if text else b""
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
            b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream), b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, at = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        at.append(len(out)); out += b"%d 0 obj%s endobj\n" % (i, o)
    x = len(out)
    return out + b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % a for a in at) + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % x


assert "Quarterly total 4182" in read("a.pdf", pdf("Quarterly total 4182"))
assert "pictures" in fails(attachments.Unreadable, read, "scan.pdf", pdf(""))
assert "damaged" in fails(attachments.Unreadable, read, "bad.pdf", b"%PDF-1.4 nothing")
print("ok")
