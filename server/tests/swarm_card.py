"""
Runs two swarm jobs with a real model: how long do they take, and do the workers write side by side?
Uses the card. Studio must have nothing loaded.
Run: python server/tests/card-log.py run xpu-env/bin/python server/tests/swarm_card.py <model.gguf> <chats> [tokens for each] [job 1 or 2]
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gguf_engine                                                # noqa: E402
import speedcheck                                                 # noqa: E402
import swarm                                                      # noqa: E402

path, chats = Path(sys.argv[1]), int(sys.argv[2])
each = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
JOBS = ["Compare four ways to heat a small workshop: electric, propane, wood stove and heat pump. For each give costs, risks and "
        "upkeep, then recommend one for a workshop used only at weekends.",
        "Write a beginner's guide to growing tomatoes on a balcony: choosing plants and pots, soil and feeding, watering, and "
        "common problems. Finish with a checklist for each week of the first month."]
if len(sys.argv) > 4:
    JOBS = [JOBS[int(sys.argv[4]) - 1]]
found = speedcheck.saved(path, gguf_engine.SYCL_BIN) or {}
t0 = time.time()
engine = gguf_engine.Engine(path, Path("/tmp") / "swarm-card.log", found.get("switches"), context=each * chats, chats=chats)
places, now, most, lock = threading.Semaphore(chats), 0, 0, threading.Lock()


def ask(messages, stop, max_tokens, schema, model):
    global now, most
    with places:
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.7, "top_p": 0.9, "reasoning_format": "auto",
                "chat_template_kwargs": {"enable_thinking": False}}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "plan", "schema": schema}}
        with lock:
            now += 1; most = max(most, now)
        try:
            for kind, item in engine.chat(body):
                if kind == "text":
                    yield "text", item
                elif kind == "done":
                    yield "done", {"tokens": item["usage"]["completion_tokens"], "reason": item["reason"],
                                   "speed": round(item["timings"]["predicted_per_second"], 1)}
        finally:
            with lock:
                now -= 1


try:
    print(f"{path.name}: loaded for {chats} in {time.time() - t0:.0f}s, {engine.context:,} tokens each", flush=True)
    for job in JOBS:
        t0, most, began, text = time.time(), 0, {}, {}
        for e in swarm.run(job, chats, engine.context, ask, engine.count):
            who, at = e.get("id"), time.time() - t0
            if e["type"] == "plan":
                print("plan:", " | ".join(t["title"] for t in e["tasks"]))
            elif e["type"] == "start":
                began[who] = at
            elif e["type"] == "text":
                text[who] = text.get(who, "") + e["text"]
            elif e["type"] == "done":
                print(f"  {who}: {began[who]:.1f} to {at:.1f} s, {e['tokens']} tokens, {e['speed']} tok/s, {e['reason']}", flush=True)
            elif e["type"] in ("failed", "error", "note"):
                print("  PROBLEM", e)
            elif e["type"] == "end":
                print(f"  all: {e['tokens']} tokens in {e['seconds']} s, {e['tokens'] / e['seconds']:.0f} tok/s, {most} at once")
        print("FINAL:", text.get("final", ""), "\n", flush=True)
finally:
    engine.close()
