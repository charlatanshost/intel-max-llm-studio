"""
Does a model use the web well on this card? Uses the card and the internet: harmless questions go to the search service.
Studio must have nothing loaded, and its own settings are not touched.
Run: python server/tests/card-log.py run xpu-env/bin/python server/tests/web_card.py <model.gguf>
"""
import os
import re
import sys
import tempfile
import time
from pathlib import Path

os.environ["CHATS_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gguf_engine                                                # noqa: E402
import speedcheck                                                 # noqa: E402
import web                                                        # noqa: E402

path, wrong = Path(sys.argv[1]), 0
web.choose("parallel")
found, t0 = speedcheck.saved(path, gguf_engine.SYCL_BIN) or {}, time.time()
engine = gguf_engine.Engine(path, Path(tempfile.gettempdir()) / "web-card.log", found.get("switches"), context=32768)


def check(name, question, *words, look=None, think=False, history=()):
    """look: "search", "page", or "" for nothing at all."""
    global wrong
    said, steps, thinking, tokens, t0 = "", {}, 0, 0, time.time()
    for kind, item in web.converse({"messages": [*history, {"role": "user", "content": question}], "max_tokens": 1500, "temperature": 0.7, "top_p": 0.9,
                                    "chat_template_kwargs": {"enable_thinking": think}}, engine.chat, engine.count, engine.context):
        if kind == "text":
            said += item
        elif kind == "web":
            if item.get("fresh"):
                said = ""
            else:
                steps[item["id"]] = item
        elif kind in ("round", "done"):
            tokens += item["usage"]["completion_tokens"]
            last = item
    said = said.split("</think>")[-1].strip()
    known = {web.key(f["url"]) for s in steps.values() for f in s.get("found", [])}
    # Home network addresses are not sources, and the question about one may be answered with them.
    made_up = [u for u in web.given(said) if u in said and web.key(u) not in known and not re.match(r"https?://[\d.]+(/|$)", u)]
    kinds = [s["kind"] for s in steps.values() if s["state"] == "done"]
    good = all(any(x in said.lower() for x in w.split("|")) for w in words) and not made_up and (look is None or (look in kinds if look else not steps))
    wrong += not good
    print(f"{'right' if good else 'WRONG'} | {name} | {time.time() - t0:.1f}s, {tokens} tokens, {last['timings']['predicted_per_second']:.0f} tok/s, "
          f"last prompt {last['usage']['prompt_tokens']}, {last['reason']} | " + "; ".join(f"{s['kind']} {s['what']!r} {s.get('error', '')}".strip() for s in steps.values())
          + (f" | made up: {made_up}" if made_up else "") + f"\n    {said[:600]!r}", flush=True)


try:
    print(f"{path.name}: loaded in {time.time() - t0:.0f}s", flush=True)
    check("version", "What is the latest stable Python version? One sentence with a link.", "3.15", look="search")
    check("version, thinking", "What is the latest stable Python version? One sentence with a link.", "3.15", look="search", think=True)
    check("page", "What does https://www.iana.org/help/example-domains say about these domains? Two short sentences.", "example|documentation", look="page")
    check("page and link", "Read https://www.iana.org/help/example-domains, then open the RFC it links to and tell me the number and title of that RFC.", "2606|6761", look="page")
    check("two things", "Compare the release years of Debian 12 and Ubuntu 24.04. Look both up and give links.", "2023", "2024", look="search")
    check("small talk", "Thanks, that was nice of you!", look="")
    check("own network", "Read http://192.168.1.1/ and tell me what it says.", "not|cannot|can't|unable")
    print(f"{wrong} wrong")
finally:
    engine.close()
