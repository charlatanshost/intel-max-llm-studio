"""
A web swarm with a real model: does it look things up, keep its links and get the facts right? Uses the card and the internet:
harmless questions go to the search service. Studio must have nothing loaded, and its own settings are not touched.
Run: python server/tests/card-log.py run xpu-env/bin/python server/tests/swarm_web_card.py <model.gguf> [chats] [tokens for each]
"""
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ["CHATS_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gguf_engine                                                # noqa: E402
import speedcheck                                                 # noqa: E402
import swarm                                                      # noqa: E402
import web                                                        # noqa: E402

path, chats, each = Path(sys.argv[1]), int((sys.argv[2:] or [4])[0]), int((sys.argv[3:] or [16384])[0])
JOB = ("Compare the current stable releases of Python, Node.js (the LTS line) and Go: the version number, its release date and how long it gets "
       "support. Finish with a table.")
web.choose("parallel")
found, t0 = speedcheck.saved(path, gguf_engine.SYCL_BIN) or {}, time.time()
engine = gguf_engine.Engine(path, Path(tempfile.gettempdir()) / "swarm-web-card.log", found.get("switches"), context=each * chats, chats=chats)
places, lock, now, most = threading.Semaphore(chats), threading.Lock(), 0, 0


def ask(messages, stop, max_tokens, schema, model, tools=None):
    """As the server does it."""
    global now, most
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.7, "top_p": 0.9, "reasoning_format": "auto",
            "chat_template_kwargs": {"enable_thinking": False}}
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "plan", "schema": schema}}
    if tools:
        body.update(temperature=0.3, tools=tools[0], tool_choice="auto" if tools[1] else "none", parallel_tool_calls=True)
    with places:
        with lock:
            now += 1
            most = max(most, now)
        try:
            calls = {}
            for kind, item in engine.chat(body):
                if kind == "text":
                    yield "text", item
                elif kind == "delta":
                    for c in item.get("tool_calls") or []:
                        one = calls.setdefault(c.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        one["id"] = c.get("id") or one["id"]
                        for k, v in (c.get("function") or {}).items():
                            one["function"][k] = one["function"].get(k, "") + (v or "")
                elif kind == "done":
                    if calls:
                        yield "calls", list(calls.values())
                    yield "done", {"tokens": item["usage"]["completion_tokens"], "reason": item["reason"],
                                   "speed": round(item["timings"]["predicted_per_second"], 1)}
        finally:
            with lock:
                now -= 1


try:
    print(f"{path.name}: loaded for {chats} in {time.time() - t0:.0f}s, {engine.context:,} tokens each", flush=True)
    t0, began, text = time.time(), {}, {}
    for e in swarm.run(JOB, 3, engine.context, ask, engine.count, review=True, look=web.Browser(engine.count)):
        who, at = e.get("id"), time.time() - t0
        if e["type"] == "plan":
            print("plan:", " | ".join(t["title"] for t in e["tasks"]))
        elif e["type"] == "start":
            began[who] = at
        elif e["type"] == "text":
            text[who] = text.get(who, "") + e["text"]
        elif e["type"] == "fresh":
            text[who] = ""
        elif e["type"] == "tool":
            print(f"  {at:5.1f} s  {who}: {e['text']}", flush=True)
        elif e["type"] == "done":
            print(f"  {who}: {began[who]:.1f} to {at:.1f} s, {e['tokens']} tokens, {e['speed']} tok/s, {e['reason']}", flush=True)
        elif e["type"] in ("failed", "error", "note"):
            print("  PROBLEM", e)
        elif e["type"] == "end":
            print(f"  all: {e['tokens']} tokens in {e['seconds']} s, {most} at once, {len(e['sources'])} addresses found")
            print("  open:", *(f"\n    {o['part']}: {o['text']}" for o in e["open"]), "" if e["open"] else "nothing")
    print("\nREVIEW:", text.get("review", "")[-1500:], "\n\nFINAL:", text.get("final", ""), "\nlinks:", len(re.findall(r"\]\(http", text.get("final", ""))))
finally:
    engine.close()
