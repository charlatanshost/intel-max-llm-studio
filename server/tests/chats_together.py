"""
Do chats answered together get the same replies as alone, and how fast is that in total?
Uses the card. Studio must have nothing loaded.
Run: python server/tests/card-log.py run xpu-env/bin/python server/tests/chats_together.py <model.gguf> <chats> [tokens for each]
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gguf_engine                                                # noqa: E402
import memory_plan                                                # noqa: E402
import speedcheck                                                 # noqa: E402

path, chats = Path(sys.argv[1]), int(sys.argv[2])
each = int(sys.argv[3]) if len(sys.argv) > 3 else 8192            # small, so that the card is not filled
TOKENS = 128
# Each chat has its own secret, so a mix-up between chats shows in the reply.
NAMES = ["Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel"]


def ask(engine, i):
    text = (f"The code word of this chat is {NAMES[i]}{i * 37 + 11}. " + f"Note {i}: the {NAMES[i]} tree grows slowly. " * (10 + 25 * i)
            + "First write the code word of this chat. Then explain in a few paragraphs how that tree grows.")
    reply, done = [], {}
    for kind, item in engine.chat({"messages": [{"role": "user", "content": text}], "max_tokens": TOKENS, "temperature": 0,
                                   "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}):
        if kind == "text":
            reply.append(item)
        elif kind == "done":
            done = item
    return "".join(reply), done["usage"]["completion_tokens"], done["timings"]["predicted_per_second"]


found = speedcheck.saved(path, gguf_engine.SYCL_BIN) or {}
t0 = time.time()
engine = gguf_engine.Engine(path, Path("/tmp") / "chats-together.log", found.get("switches"),
                            context=each * chats, chats=chats)
try:
    print(f"{path.name}: loaded for {chats} in {time.time() - t0:.0f}s, {engine.context:,} tokens each, "
          f"{memory_plan.card_free():,} MiB free", flush=True)
    alone = [ask(engine, i) for i in range(chats)]
    together = [None] * chats

    def work(i):
        together[i] = ask(engine, i)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(chats)]
    t0 = time.time()
    [t.start() for t in threads], [t.join() for t in threads]
    took = time.time() - t0
    print(f"alone: {sum(a[2] for a in alone) / chats:.1f} tok/s. Together: {sum(t[1] for t in together) / took:.1f} tok/s in "
          f"total with prompts, {sum(t[2] for t in together) / chats:.1f} for each")
    for i in range(chats):
        a, t = alone[i][0], together[i][0]
        same = next((n for n, (x, y) in enumerate(zip(a, t)) if x != y), min(len(a), len(t)))
        word = f"{NAMES[i]}{i * 37 + 11}"
        others = [f"{NAMES[k]}{k * 37 + 11}" for k in range(chats) if k != i]
        mixed = any(o in t for o in others)
        print(f"  chat {i}: {'same reply' if a == t else f'same for {same} of {len(a)} characters'}, "
              f"code word {'ok' if word in t else 'MISSING'}{', MIXED UP WITH ANOTHER CHAT' if mixed else ''}")
        if a != t:
            print(f"    alone:    {a[max(0, same - 40):same + 110]!r}\n    together: {t[max(0, same - 40):same + 110]!r}")
finally:
    engine.close()
