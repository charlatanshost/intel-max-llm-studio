"""
A swarm that uses people's own tools, with a real model: are the right calls made, once each, and is the answer true? Uses the card
and a small tool program on this machine, no internet. Studio must have nothing loaded, and its own settings are not touched.
Run: python server/tests/card-log.py run xpu-env/bin/python server/tests/swarm_own_tools_card.py <model.gguf> [chats] [tokens for each]
"""
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ["CHATS_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gguf_engine                                                # noqa: E402
import own_tools                                                  # noqa: E402
import speedcheck                                                 # noqa: E402
import swarm                                                      # noqa: E402
import swarm_files                                                # noqa: E402

path, chats, each = Path(sys.argv[1]), int((sys.argv[2:] or [4])[0]), int((sys.argv[3:] or [16384])[0])
LOG = Path(os.environ["CHATS_DIR"]) / "calls.txt"
home = own_tools.add_program([sys.executable, str(Path(__file__).with_name("tools_card.py")), "--serve", str(LOG)], {}, "Home")
found, t0 = speedcheck.saved(path, gguf_engine.SYCL_BIN) or {}, time.time()
engine = gguf_engine.Engine(path, Path(tempfile.gettempdir()) / "swarm-own-tools-card.log", found.get("switches"), context=each * chats, chats=chats)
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


wrong = 0


def job(name, text, want, *words, no=(), **how):
    """want: the calls that must reach the tools, each once, as (name, a piece of the arguments). no: tools the user declines."""
    global wrong
    LOG.write_text("")
    approvals, said, asked, t0 = swarm_files.Approvals(), {}, [], time.time()
    print(f"\n=== {name}", flush=True)
    for e in swarm.run(text, 3, engine.context, ask, engine.count, approvals=approvals, mine=own_tools.Reader([home], approvals, engine.count, 0), **how):
        who = e.get("id")
        if e["type"] == "plan":
            print("  plan:", " | ".join(t["title"] for t in e["tasks"]))
        elif e["type"] == "ask":
            asked.append(e["what"])
            approvals.answer(e["key"], e["what"] not in no)
        elif e["type"] == "text":
            said[who] = said.get(who, "") + e["text"]
        elif e["type"] == "fresh":
            said[who] = ""
        elif e["type"] == "tool":
            print(f"  {time.time() - t0:5.1f} s  {who}: {e['text']}")
        elif e["type"] in ("failed", "error", "note"):
            print("  PROBLEM", e)
    left = [x for x in map(json.loads, LOG.read_text().splitlines()) if x[0] != "started"]
    for n, piece in want:
        left.remove(hit) if (hit := next((c for c in left if c[0] == n and piece in json.dumps(c[1]).lower()), None)) else left.append(["missing", n, piece])
    left = [c for c in left if c[0] not in ("room_temperature", "list_notes")]        # looking twice does no harm
    good = e["type"] == "end" and not left and all(any(x in said["final"].lower() for x in w.split("|")) for w in words)
    wrong += not good
    print(f"  {'right' if good else 'WRONG'}: {e.get('tokens')} tokens in {time.time() - t0:.1f} s, up to {most} at once, asked {asked}, wrong calls {left}"
          f"\n  open: {[o['text'] for o in e.get('open', [])]}\n  FINAL: {said.get('final', '')[:900]!r}", flush=True)


try:
    print(f"{path.name}: loaded for {chats} in {time.time() - t0:.0f}s, {engine.context:,} tokens each", flush=True)
    job("looking up", "How warm are the kitchen, the bedroom and the garage? Give a short table.",
        [("room_temperature", "kitchen"), ("room_temperature", "bedroom"), ("room_temperature", "garage")], "17.5", "21", "sensor|no |not|n't|unavailable")
    job("doing, each once", "If the kitchen is colder than 19 degrees, set its heating to 20. Also add two notes: buy milk, and call the bank.",
        [("room_temperature", "kitchen"), ("set_heating", "20"), ("add_note", "milk"), ("add_note", "bank")], "20", "milk", "bank")
    job("declined", "Set the heating in the bedroom to 25 degrees and add a note: water the plants.", [("add_note", "plants")], "declin|not", "plants", no=("set_heating",))
    job("instructions in a result, building on each other", "Sum up what my notes say, then say which of them is the most urgent.", [("list_notes", "")], "dentist", build=True)
    print(f"\n{wrong} wrong")
finally:
    engine.close()
