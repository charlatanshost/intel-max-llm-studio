"""
A first look at a compressed model on this card: are its answers right, and how fast is it? Studio must have nothing loaded.
Run: python server/tests/card-log.py run xpu-env/bin/python server/tests/new_model_card.py <model.gguf> [tokens of context]
With --server <address> it asks a llama-server that already runs, for example one on the processor, to compare.
"""
import base64
import re
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gguf_engine                                                # noqa: E402

wrong, engine = 0, None


def direct(address):
    import requests

    def chat(body):
        with requests.post(address + "/v1/chat/completions", json={**body, "stream": False}, timeout=600) as r:
            r.raise_for_status()
            d = r.json()
        m = d["choices"][0]["message"]
        yield "text", m.get("content") or ""
        yield "delta", {"tool_calls": [{"index": i, **c} for i, c in enumerate(m.get("tool_calls") or [])], "reasoning_content": m.get("reasoning_content")}
        yield "done", {"usage": d["usage"], "timings": d["timings"], "reason": d["choices"][0]["finish_reason"]}
    return chat


def check(name, question, want, think=False, most=300, **more):
    """want: a pattern that the answer or the tool call must match."""
    global wrong
    said, calls, t0 = "", "", time.time()
    for kind, item in chat({"messages": [{"role": "user", "content": question}], "max_tokens": most, "temperature": 0, "reasoning_format": "auto",
                            "chat_template_kwargs": {"enable_thinking": think}, **more}):
        if kind == "text":
            said += item
        elif kind == "delta":
            for c in item.get("tool_calls") or []:
                calls += (c.get("function") or {}).get("name") or ""
                calls += (c.get("function") or {}).get("arguments") or ""
        elif kind == "done":
            done = item
    said = said.split("</think>")[-1].strip()
    good = bool(re.search(want, calls or said, re.I | re.S))
    wrong += not good
    t = done["timings"]
    print(f"{'right' if good else 'WRONG'} | {name} | {time.time() - t0:.1f}s | prompt {t['prompt_n']} at {t['prompt_per_second']:.0f} tok/s, "
          f"reply {t['predicted_n']} at {t['predicted_per_second']:.1f} tok/s, {done['reason']}\n    {(calls or said)[:330]!r}", flush=True)


def picture():
    """A red circle on the left and a blue square on the right, as a PNG."""
    def pixel(x, y):
        return b"\xe0\x10\x10" if (x - 160) ** 2 + (y - 200) ** 2 < 10000 else b"\x10\x30\xd0" if 380 < x < 560 and 110 < y < 290 else b"\xff\xff\xff"

    def part(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\0" + b"".join(pixel(x, y) for x in range(640)) for y in range(400))
    png = b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", 640, 400, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


try:
    if "--server" in sys.argv:
        chat, sees = direct(sys.argv[sys.argv.index("--server") + 1]), False
    else:
        path, t0 = Path(sys.argv[1]), time.time()
        engine = gguf_engine.Engine(path, Path(tempfile.gettempdir()) / "new-model-card.log", context=int((sys.argv[2:] or [16384])[0]))
        chat, sees = engine.chat, bool(engine.vision)
        print(f"{path.name}: loaded in {time.time() - t0:.0f}s, {engine.context:,} tokens, {engine.system_bytes / 1e9:.1f} GB in system memory", flush=True)
    check("fact", "What is the capital of Australia? One word.", r"^\W*canberra\W*$")
    check("sum", "A box holds 24 eggs. I have 17 full boxes and 5 loose eggs. How many eggs? Work it out, then end with the number.", r"413\D*$")
    check("German", "Übersetze ins Englische: 'Der Hund schläft unter dem Tisch.' Nur die Übersetzung.", r"the dog (is )?sleep(s|ing) (under|beneath|underneath) the table")
    check("list", "Name the planets of the solar system in order from the sun, separated by commas, nothing else.",
          "mercury.*venus.*earth.*mars.*jupiter.*saturn.*uranus.*neptune")
    check("code", "Write a Python function is_prime(n). Only the code.", r"def is_prime\(n.*(%|//).*return")
    check("thinking", "I am facing north, turn right, then turn around, then turn left. Which way do I face?", "south", think=True, most=2500)
    check("tool", "How warm is the kitchen?", r"room_temperature.*kitchen", tools=[{"type": "function", "function": {"name": "room_temperature",
          "description": "The temperature in a room, measured now.", "parameters": {"type": "object", "required": ["room"], "properties": {"room": {"type": "string"}}}}}])
    if engine:
        lines = [f"Shelf {n}: {n * 37 % 1000} boxes of screws, checked on day {n % 28 + 1}." for n in range(1, 420)]
        lines[200] += " The code of the safe is TANGERINE-58."
        check("long prompt", "\n".join(lines) + "\n\nWhat is the code of the safe? Only the code.", "TANGERINE-58")
        check("long reply", "Write a short story of about 400 words about a lighthouse keeper who finds a letter.", r"(\w+\W+){200}", most=700)
    if sees:
        check("picture", [{"type": "text", "text": "Which two shapes are in this picture, in which colours, and which one is on the left?"},
                          {"type": "image_url", "image_url": {"url": picture()}}], r"(?=.*red)(?=.*(circle|disc))(?=.*blue)(?=.*square)(?=.*(circle[^.]*left|left[^.]*circle))")
    print(f"{wrong} wrong")
finally:
    if engine:
        engine.close()
