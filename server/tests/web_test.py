"""Web search and page reading, against made-up sites on this machine. Needs no internet and no card."""
import gzip
import http.server
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

os.environ["CHATS_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).parents[1]))
import web  # noqa: E402


def fails(f, *a, say=""):
    try:
        f(*a)
    except web.Failed as exc:
        assert say in str(exc), exc
        return
    raise AssertionError(f"{a} was not refused")


# Addresses
for a in ("127.0.0.1", "10.1.2.3", "192.168.1.1", "172.20.0.1", "169.254.169.254", "100.64.0.1", "0.0.0.0", "224.0.0.1", "255.255.255.255",
          "::1", "::", "fe80::1", "fe80::1%eth0", "fc00::1", "::ffff:192.168.1.1", "::ffff:127.0.0.1", "2002:c0a8:0101::1", "64:ff9b::c0a8:101", "ff02::1"):
    assert not web.public(a), a
for a in ("8.8.8.8", "2606:4700:4700::1111", "64:ff9b::808:808"):
    assert web.public(a), a
near = web._near
web._near = lambda: [web.ipaddress.ip_network("2606:4700:4700::/56")]
assert not web.public("2606:4700:4700::1111")
web._near = near
for u in ("file:///etc/passwd", "ftp://a.org/", "http://a.org:8001/", "http://me:pw@a.org/", "http://", "javascript:alert(1)", None, 5, "http://a.org:x/", "https://a.org/" + "x" * 2000):
    assert not web.key(u), u
assert web.key("http://www.A.org/x/") == web.key("https://a.org/x#part") != web.key("https://a.org/x?y=1")
assert web.given("See https://a.org/x_(y), (b.org/z) or c.co.uk. Not me@d.org or v1.2.3") == ["https://a.org/x_(y)", "https://b.org/z", "https://c.co.uk"]
for host in ("localhost", "127.0.0.1", "0x7f.1", "2130706433", "[::1]"):
    fails(web.read, f"http://{host}/", say="public web")

# Pages
PAGE = """<!doctype html><title>A &amp; B</title><nav>Menu <a href=/menu>Menu</a></nav><main><h1>Head</h1><p>First   text.<p>Second <a href="/two#x">page two</a>
<script>bad()</script><div style="display: none">HIDDEN<div>x</div></div><span hidden>HIDDEN</span><ul><li>one<li>two</ul><table><tr><td>a<td>b</table><pre>def f():
    return 1</pre>""" + "<p>Long enough to count. " * 40 + "</main><footer>Foot</footer>"
p = web.page_text(PAGE, "https://a.org/dir/")
assert p["title"] == "A & B" and p["links"] == [("page two", "https://a.org/two")], p["links"]
assert "HIDDEN" not in p["text"] and "Menu" not in p["text"] and "bad" not in p["text"] and "Foot" not in p["text"]
assert "# Head" in p["text"] and "First text." in p["text"] and "- one\n- two" in p["text"] and "    return 1" in p["text"], p["text"][:300]
langs = "<main>" + "Words that matter. " * 40 + "<ul>" + "".join(f"<li><a href=/{i}>Lang {i}</a>" for i in range(20)) + "</ul><p>See also</p><ul><li><a href=/a>One</a><li><a href=/b>Two</a></ul></main>"
p = web.page_text(langs, "https://a.org")
assert "Lang" not in p["text"] and "- One\n- Two" in p["text"] and len(p["links"]) == 22, p["text"][-200:]
assert web.page_text("<body style='display:none'><p>Shown later by a program</p>", "https://a.org")["text"] == "Shown later by a program"


class Site(http.server.BaseHTTPRequestHandler):
    seen, busy = [], 0

    def log_message(self, *a):
        pass

    def do_GET(self):
        Site.seen.append((self.path, dict(self.headers)))
        body, kind, more, code = b"", "text/html", {}, 200
        if self.path == "/page":
            body = PAGE.encode()
        elif self.path == "/packed":
            body, more = gzip.compress(PAGE.encode()), {"Content-Encoding": "gzip"}
        elif self.path == "/bomb":
            body, more, kind = gzip.compress(b"a" * 60_000_000), {"Content-Encoding": "gzip"}, "text/plain"
        elif self.path == "/away":
            code, more = 302, {"Location": "/page"}
        elif self.path == "/home":
            code, more = 302, {"Location": "http://192.168.1.1/"}
        elif self.path == "/port":
            code, more = 302, {"Location": "http://site.test:8001/"}
        elif self.path == "/round":
            code, more = 302, {"Location": "/round"}
        elif self.path == "/latin":
            body, kind = "caf\xe9".encode("latin-1"), "text/plain; charset=iso-8859-1"
        elif self.path == "/file":
            body, kind = b"\x00\x01", "application/zip"
        elif self.path == "/slow":
            self.send_response(200)
            self.end_headers()
            try:
                for _ in range(100):
                    self.wfile.write(b"x")
                    web.time.sleep(.1)
            except OSError:
                pass
            return
        elif self.path.startswith("/search") and Site.busy:
            Site.busy, code = Site.busy - 1, 429
        elif self.path.startswith("/search"):
            kind = "application/json"
            body = json.dumps({"results": [{"title": "T", "url": "https://none.test/x", "content": "c"}, {"title": "bad", "url": "http://a.org:22/", "content": ""}]}).encode()
        else:
            code = 404
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for k, v in more.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
threading.Thread(target=server.serve_forever, daemon=True).start()
port = server.server_port
fails(web.read, "http://127.0.0.1/page", say="public web")
assert not Site.seen
# From here on, site.test stands for a public site.
resolve, create = web._resolve, web.socket.create_connection
web._resolve = lambda host, p: ["203.0.113.9"] if host == "site.test" else resolve(host, p)
web.socket.create_connection = lambda where, *a, **k: create(("127.0.0.1", port) if where[0] == "203.0.113.9" else where, *a, **k)
B = "http://site.test"
assert web.read(B + "/page")["title"] == "A & B" == web.read(B + "/packed")["title"]
assert web.read(B + "/away")["url"] == B + "/page" and web.read(B + "/latin")["text"] == "café"
head = {k.lower() for k in Site.seen[0][1]}
assert not head & {"cookie", "authorization", "referer"}, head
assert len(web.read(B + "/bomb")["text"]) <= web.MOST_BYTES
fails(web.read, B + "/home", say="public web")
fails(web.read, B + "/port", say="cannot be opened")
fails(web.read, B + "/round", say="next")
fails(web.read, B + "/file", say="a file")
fails(web.read, B + "/none", say="does not exist")
web.SECONDS, t0 = 1, web.time.monotonic()
fails(web.read, B + "/slow", say="too long")
assert web.time.monotonic() - t0 < 3
web.SECONDS = 20

# Settings
assert web.settings()["service"] == "off"
fails(web.search, "x", say="no search service")
fails(web.choose, "other")
fails(web.choose, "searxng", "file:///x", say="address")
fails(web.choose, "searxng", "http://127.0.0.1:1", say="your SearXNG server cannot be reached")
web.choose("searxng", f"127.0.0.1:{port}/")
assert web.settings() == {"service": "searxng", "address": f"http://127.0.0.1:{port}"}
assert [r["url"] for r in web.search(" some  words ")] == ["https://none.test/x"]
web.PAUSE, Site.busy = .1, 1
assert web.search("again")
Site.busy = 2
fails(web.search, "again", say="too many searches")


# The conversation, with a made-up model
def talk(script, messages=None, context=8000, links=()):
    """script: what the model does each round, a text or a list of (tool, arguments)."""
    bodies, rounds = [], iter(script)

    def ask(body):
        bodies.append(json.loads(json.dumps(body)))
        do = next(rounds)
        yield "delta", {"reasoning_content": "hm"}
        if isinstance(do, str):
            yield from ((k, v) for k, v in [("text", do)] if v)
        else:
            for i, (name, args) in enumerate(do):
                args = args if isinstance(args, str) else json.dumps(args)
                yield "delta", {"tool_calls": [{"index": i, "id": f"c{i}", "function": {"name": name, "arguments": args[:3]}}]}
                yield "delta", {"tool_calls": [{"index": i, "function": {"arguments": args[3:]}}]}
        yield "done", {"reason": "stop", "usage": {"total_tokens": 500}}
    out = list(web.converse({"messages": messages or [{"role": "user", "content": "Hi"}], "max_tokens": 1000}, ask, lambda t: len(t) // 4, context, links))
    shown = ""
    for k, v in out:
        shown = "" if k == "web" and v.get("fresh") else shown + v if k == "text" else shown
    assert out[-1][0] == "done"
    return shown, bodies, [v for k, v in out if k == "web" and "state" in v]


shown, bodies, steps = talk(["Hello"])
assert shown == "<think>\nhm\n</think>\n\nHello" and not steps and bodies[0]["messages"][0]["role"] == "system"
shown, bodies, steps = talk([[("web_search", {"query": "q"})], [("read_page", {"url": "https://none.test/x"})], "Done"])
assert shown.endswith("Done") and [s["state"] for s in steps] == ["running", "done", "running", "failed"], steps
assert "none.test/x" in bodies[1]["messages"][-1]["content"] and [m["role"] for m in bodies[2]["messages"]] == ["system", "user", "assistant", "tool", "assistant", "tool"]
# A made-up address is not opened, whatever it carries. One the user wrote is, and then the links on it.
Site.seen.clear()
_, bodies, steps = talk([[("read_page", {"url": B + "/page?secret=1"})], "No"], [{"role": "user", "content": "Read site.test/page"}])
assert steps[1]["state"] == "failed" and not Site.seen
web.key.__globals__["given"], real = lambda t: [B + "/page"] if "site.test" in t else [], web.given
_, bodies, steps = talk([[("read_page", {"url": B + "/page"})], [("read_page", {"url": B + "/two"})], "Ok"], [{"role": "user", "content": "Read site.test/page"}])
assert steps[1]["state"] == "done" and "First text" in bodies[1]["messages"][-1]["content"] and "does not exist" in steps[3]["error"], steps
web.given = real
_, _, steps = talk([[("read_page", {"url": B + "/page"})], "Ok"], links=[B + "/page"])
assert steps[1]["state"] == "done"
# Without end, with broken arguments, unknown tools, no words, and no room.
shown, bodies, steps = talk([[("web_search", {"query": "q"})]] * web.ROUNDS + ["End"])
assert shown.endswith("End") and bodies[-1]["tool_choice"] == "none" and len(bodies) == web.ROUNDS + 1
_, bodies, _ = talk([[("web_search", '{"query": "q')], "End"])
assert bodies[1]["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{}"
_, bodies, steps = talk([[("rm", {"x": 1})], "End"])
assert not steps and "no such tool" in bodies[1]["messages"][-1]["content"]
shown, bodies, _ = talk([[("web_search", {"query": "q"})], "", "End"])
assert shown.endswith("End") and bodies[-1]["tool_choice"] == "none"
_, bodies, _ = talk([[("web_search", {"query": "q"})], "End"], context=1200)
assert "no room" in bodies[1]["messages"][-1]["content"] and bodies[1]["tool_choice"] == "none"
# One more call written as the answer: it is asked once more, and what it wrote is never shown.
CALL = "\n<tool_call>\n<function=web_search>\n</function>\n</tool_call>"
shown, bodies, _ = talk([[("web_search", {"query": "q"})]] * web.ROUNDS + [CALL, "End"])
assert shown.endswith("End") and "tool_call" not in shown and "plain words" in bodies[-1]["messages"][-1]["content"] and bodies[-1]["tool_choice"] == "none"
shown, bodies, _ = talk([[("web_search", {"query": "q"})]] * web.ROUNDS + [CALL, CALL])
assert "tool_call" not in shown and "more precise" in shown and len(bodies) == web.ROUNDS + 2
shown, _, _ = talk(["Write <tool_call> like this"])
assert shown.endswith("like this")
print("ok")
