"""
Does a model answer well from a large folder of documents on this card? Uses the card. Studio must have nothing loaded, and its own folders
are not touched. Made-up documents are hidden among the real ones, so that nothing can be answered from memory.
Run: python server/tests/card-log.py run xpu-env/bin/python server/tests/documents_card.py <model.gguf> <folder with RFCs as text, among them rfc1149.txt>
"""
import os
import re
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CHATS_DIR", tempfile.mkdtemp())      # give the folder of an earlier run to use what it prepared
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import attachments                                                # noqa: E402
import documents                                                  # noqa: E402
import gguf_engine                                                # noqa: E402
import meaning                                                    # noqa: E402
import memory_plan                                                # noqa: E402
import speedcheck                                                 # noqa: E402
import web                                                        # noqa: E402

STEPS = ["Tell the control room", "Close valve A3", "Drain the upper tank", "Wait for the blue lamp", "Switch off the feeder", "Lock the grille",
         "Open the bypass", "Note the meter reading", "Close valve C9", "Cover the intake", "Hang up the red sign", "Sign the green book"]
FILLER = "Take care, work with a second person and keep the floor dry. Anything unusual goes into the shift report the same day. " * 5
HIDDEN = {
    "memo-keys.txt": "Memo on keys\n\nThe spare key for the Halvorsen pump house has the number K-7714 and hangs in cabinet 12.",
    "plant/chiller.md": "# Chiller\n\nOn battery backup the chiller keeps going for 37 minutes. After that it stops by itself.",
    "staff/news-may.txt": "News in May\n\nSince 3 May, Ivo Brandt has taken over from Marta Quill as site lead.",
    "staff/phones.csv": "name,extension\nMarta Quill,4410\nIvo Brandt,4482\nLena Ostrow,4467\n",
    "plant/shutdown.txt": "Shutdown procedure of the Halvorsen plant\n\n" + "\n\n".join(f"Step {i}: {s}. {FILLER}" for i, s in enumerate(STEPS, 1))}
path, wrong = Path(sys.argv[1]), 0
old = [f for f in documents.listing() if f["name"] == "Test"]
folder, t0, chars = old[0]["id"] if old else documents.create("Test")["id"], time.time(), 0
for f in [] if old else sorted(Path(sys.argv[2]).glob("*")):
    text = attachments.text_of(f.name, f.read_bytes())
    chars += len(text)
    documents.add(folder, f.name, 1, 1, text)
for name, text in () if old else HIDDEN.items():
    documents.add(folder, name, 1, 1, text)
print(f"{documents.about(folder)['files']} files, {chars / 1e6:.1f} million characters, added in {time.time() - t0:.1f}s, in {os.environ['CHATS_DIR']}", flush=True)
if meaning.installed() and "words-only" not in sys.argv:
    documents.helper = meaning.Helper(Path(tempfile.gettempdir()) / "documents-meaning.log", lambda kind, text: print(f"  [{kind}] {text}", flush=True))
    free, t0 = memory_plan.card_free(), time.time()
    documents.helper.question("Start")
    print(f"small model: started in {time.time() - t0:.1f}s, takes {free - memory_plan.card_free()} MiB of the card", flush=True)
    t0, n = time.time(), 0
    while k := documents.prepare(folder):
        n += k
    print(f"{n} passages prepared in {time.time() - t0:.0f}s, {n / (time.time() - t0):.0f} a second, {free - memory_plan.card_free()} MiB of the card now", flush=True)
for _ in range(2):
    t0 = time.time()
    documents.search(folder, "How long can the cooling go on when the power fails?")
    print(f"one search: {1000 * (time.time() - t0):.0f} ms", flush=True)
found, t0 = speedcheck.saved(path, gguf_engine.SYCL_BIN) or {}, time.time()
engine = gguf_engine.Engine(path, Path(tempfile.gettempdir()) / "documents-card.log", found.get("switches"), context=32768)


def check(name, question, *words, tools=True, cites=True):
    global wrong
    said, steps, seen, first, tokens, t0 = "", [], set(), None, 0, time.time()
    look = documents.Reader(folder, engine.count, engine.context, can_search=tools)
    body = {"messages": [{"role": "user", "content": question}], "max_tokens": 1500, "temperature": 0.7, "top_p": 0.9, "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        talk = web.converse(body, engine.chat, engine.count, engine.context, look=look)
    else:
        seen |= {p["n"] for p in look.begin(body["messages"])}
        talk = engine.chat(body)
    for kind, item in talk:
        if kind == "text":
            first = first or time.time() - t0
            said += item
        elif kind == "web":
            if item.get("fresh"):
                said = ""
            elif item["state"] != "running":
                seen |= {p["n"] for p in item.get("found", [])}
                steps.append(f"{item['kind']} {item['what']!r}" + (" FAILED " + item["error"] if item["state"] == "failed" else ""))
        elif kind in ("round", "done"):
            tokens, last = tokens + item["usage"]["completion_tokens"], item
    said = said.split("</think>")[-1].strip()
    named = {int(n) for x in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", said) for n in x.split(",")}
    good = all(any(x in said.lower() for x in w.lower().split("|")) for w in words) and named <= seen and bool(named) >= cites
    wrong += not good
    print(f"{'right' if good else 'WRONG'} | {name} | {time.time() - t0:.1f}s, first word {first or 0:.1f}s, {tokens} tokens, {last['timings']['predicted_per_second']:.0f} tok/s, "
          f"last prompt {last['usage']['prompt_tokens']} | {'; '.join(steps[1:]) or 'no more searches'} | named {sorted(named)} of {len(seen)}\n    {said[:700]!r}", flush=True)


try:
    print(f"{path.name}: loaded in {time.time() - t0:.0f}s", flush=True)
    check("one fact", "What is the number of the spare key for the Halvorsen pump house?", "K-7714")
    check("other words", "How long can we go on cooling when the electricity fails?", "37")
    check("two documents", "Who is the site lead now, and what is their phone extension?", "Brandt", "4482")
    check("a long document", "List all steps of the Halvorsen shutdown procedure in order, only their names.", *STEPS)
    check("a real one", "What is the MTU of IP over avian carriers, in milligrams?", "256")
    check("not in there", "What is the wifi password of the Halvorsen pump house?", "not|no mention|no information|don't|doesn't", cites=False)
    check("without tools", "What is the number of the spare key for the Halvorsen pump house?", "K-7714", tools=False)
    print(f"{wrong} wrong")
finally:
    engine.close()
    if documents.helper:
        documents.helper.stop()
