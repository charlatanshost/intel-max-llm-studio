"""
Can a model see on this card, and how long does a picture take? Uses the card. Studio must have nothing loaded.
Run: python server/tests/card-log.py run xpu-env/bin/python server/tests/pictures_card.py <model.gguf> [picture.png ...]
"""
import base64
import struct
import sys
import threading
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gguf_engine                                                # noqa: E402
import memory_plan                                                # noqa: E402
import speedcheck                                                 # noqa: E402

path, own = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
CHATS = 2


def halves(left, right, w=640, h=480) -> bytes:
    """A PNG with one color on the left and another on the right."""
    chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    row = b"\0" + bytes(left) * (w // 2) + bytes(right) * (w - w // 2)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(row * h)) + chunk(b"IEND", b"")


def ask(engine, text, picture=None, tokens=60):
    kind = "jpeg" if picture and picture[:2] == b"\xff\xd8" else "png"
    content = [{"type": "text", "text": text}]
    if picture:
        content.insert(0, {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64," + base64.b64encode(picture).decode()}})
    reply, done, t0, first = [], {}, time.time(), None
    for kind, item in engine.chat({"messages": [{"role": "user", "content": content}], "max_tokens": tokens, "temperature": 0,
                                   "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}):
        if kind == "text":
            first = first or time.time() - t0
            reply.append(item)
        elif kind == "done":
            done = item
    return "".join(reply).strip(), f"{done['usage']['prompt_tokens']} tokens read, first word after {first or 0:.2f}s, {done['timings']['predicted_per_second']:.0f} tok/s"


RED, GREEN, BLUE, YELLOW = (220, 0, 0), (0, 150, 0), (0, 0, 220), (250, 220, 0)
WHICH = "The picture has two halves. Which color is left and which is right? Answer like: left X, right Y."
found, wrong = speedcheck.saved(path, gguf_engine.SYCL_BIN) or {}, 0
before, t0 = memory_plan.card_free(), time.time()
engine = gguf_engine.Engine(path, Path("/tmp") / "pictures-card.log", found.get("switches"), context=16384 * CHATS, chats=CHATS)


def check(name, result, *words):
    global wrong
    good = all(w in result[0].lower() for w in words)
    wrong += not good
    print("right" if good else "WRONG", "|", name, "|", result[0][:400].replace("\n", " "), "|", result[1], flush=True)


try:
    print(f"{path.name}: loaded in {time.time() - t0:.0f}s, vision part {engine.vision}, {before - memory_plan.card_free():,} MiB used, "
          f"{memory_plan.card_free():,} MiB free", flush=True)
    check("no picture", ask(engine, "What is the capital of France? One word."), "paris")
    check("small picture", ask(engine, WHICH, halves(RED, BLUE)), "left red", "right blue")
    check("again", ask(engine, WHICH, halves(RED, BLUE)), "left red", "right blue")
    check("1920 x 1080", ask(engine, WHICH, halves(GREEN, YELLOW, 1920, 1080)), "left green", "right yellow")
    for p in own:
        check(p.name, ask(engine, "Describe this picture in one or two sentences, with any text in it.", p.read_bytes(), 120))
    out = {}
    jobs = {"together 1": halves(BLUE, GREEN), "together 2": halves(YELLOW, RED)}
    threads = [threading.Thread(target=lambda n=n, d=d: out.update({n: ask(engine, WHICH, d)})) for n, d in jobs.items()]
    [t.start() for t in threads], [t.join() for t in threads]
    check("together 1", out["together 1"], "left blue", "right green")
    check("together 2", out["together 2"], "left yellow", "right red")
    print(f"{memory_plan.card_free():,} MiB free at the end")
finally:
    engine.close()
print(f"{wrong} wrong")
