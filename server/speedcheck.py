"""
Checks how fast a GGUF model runs on this card, the first time it is loaded.

The engine has several speedups that help most models. This times the model with each one
switched off, compares the answers, and keeps the fastest combination that answers the same.
It also times every step of a reply, which shows where a faster step would help next.

It runs in short turns between chats, with the model loaded, so nobody has to wait for it.
"""

import http.client
import json
import os
import statistics
import time
from pathlib import Path

RESULTS = Path(__file__).parent / "speed-checks.json"
VERSION = 1                 # raise this to check every model again
GAIN = 1.05                 # a change has to be this much faster to be kept
# How far answers may move, as an average change in probability. The same maths done in another
# order always moves them a little, and how much depends on the model, so that is measured too.
ROUNDING = 0.03             # this much is always fine
ROUNDING_TIMES = 2          # otherwise up to this many times the model's own rounding

# What each switch does, for people, and the setting that turns it off.
SWITCHES = [
    ("Combined steps", {"GGML_SYCL_ENABLE_FUSION": 0}),
    ("Faster expert multiplies", {"GGML_SYCL_MOE_ESIMD": 0}),
    ("Faster attention for replies", {"GGML_SYCL_FA_ONE": 0}),
    ("Attention with position bias", {"GGML_SYCL_FA_BIAS": 0}),
    ("Faster attention products", {"GGML_SYCL_ATTN_KQ": 0}),
    ("Wide multiply for replies", {"GGML_SYCL_MMVQ_WIDE": 0}),
    ("Wide multiply for prompts", {"GGML_SYCL_XMX_MERGE_CHUNKS": 0}),
]
PLAIN = {k: v for _, off in SWITCHES for k, v in off.items()}

STORY = ("The lighthouse keeper wrote in the log every evening. On Monday the wind came from the north and "
         "two fishing boats returned early. On Tuesday the fog was thick and the horn sounded all night. "
         "On Wednesday a letter arrived from the mainland with news of the new lamp. ")
REPLY_PROMPT = STORY + "On Thursday"
REPLY_TOKENS = 48
ANSWER_TOKENS = 32
ANSWER_PROMPTS = [
    REPLY_PROMPT,
    "The capital of Italy is Rome. The capital of Spain is Madrid. The capital of",
    "def add(a, b):\n    return a + b\n\ndef multiply(a, b):\n    return",
]


class Interrupted(Exception):
    """The model was unloaded, or the engine stopped."""


def key(model: Path, engine: Path) -> str:
    """Changes with the model file and the engine, so an old result is not used for a new one."""
    m, lib = model.stat(), engine.parent / "libggml-sycl.so"
    built = int((lib if lib.exists() else engine).stat().st_mtime)
    return f"{VERSION}:{model.name}:{m.st_size}:{engine.parent.parent.name}:{built}"


def _read() -> dict:
    try:
        return json.loads(RESULTS.read_text())
    except (OSError, ValueError):
        return {}


def saved(model: Path, engine: Path) -> dict | None:
    return _read().get(key(model, engine))


def save(model: Path, engine: Path, result: dict) -> None:
    everything = _read()
    # One result per model file is enough.
    everything = {k: v for k, v in everything.items() if k.split(":")[1] != model.name}
    everything[key(model, engine)] = result
    tmp = RESULTS.with_suffix(".tmp")
    tmp.write_text(json.dumps(everything, indent=1))
    os.replace(tmp, RESULTS)


def compare(a: list, b: list) -> float:
    """How far apart two replies are: 0 is the same, 1 is nothing in common. Averages the change in
    the likeliest words' probabilities, up to and including the first different word. After that
    the replies are about different texts and can't be compared."""
    moved = []
    for x, y in zip(a, b):
        p, q = x["p"], y["p"]
        # A word missing from one list is at most as likely as the last word on it.
        low_p, low_q = min(p.values(), default=0), min(q.values(), default=0)
        moved.append(sum(abs(p.get(i, min(low_p, q.get(i, 0))) - q.get(i, min(low_q, p.get(i, 0))))
                         for i in p.keys() | q.keys()) / 2)
        if x["id"] != y["id"]:
            break
    return sum(moved) / len(moved) if moved else 1.0


def check(engine, turn, progress) -> dict:
    """turn() is a context manager that gives this the engine for one short run at a time.
    progress(done, total) is called along the way."""
    names = ["now"] + [n for n, _ in SWITCHES]
    settings = {"now": {}, **dict(SWITCHES)}
    total = len(ANSWER_PROMPTS) * 4 + len(names) - 1 + 2 * 2 * len(names) + 3
    done = 0

    def run(switches, prompt, tokens, probs=0, profile=False, cache=False):
        nonlocal done
        with turn():
            try:
                engine.set_switches(switches, profile)
                return engine.complete(prompt, tokens, probs, cache)
            except (OSError, RuntimeError, http.client.HTTPException) as exc:
                raise Interrupted(str(exc)) from exc
            finally:
                engine.set_switches(engine.switches)
                done += 1
                progress(min(done, total), total)

    def answers(switches, split=False):
        replies = []
        for prompt in ANSWER_PROMPTS:
            if split:           # read the prompt in two parts, which rounds differently
                run(switches, prompt[:len(prompt) // 2].rsplit(" ", 1)[0], 1)
            replies.append(run(switches, prompt, ANSWER_TOKENS, probs=10, cache=split)["words"])
        return replies

    def apart(a, b):
        return round(statistics.mean(map(compare, a, b)), 4)

    plain = answers(PLAIN)
    rounding = apart(plain, answers(PLAIN, split=True))
    limit = max(ROUNDING, ROUNDING_TIMES * rounding)
    drift = apart(plain, answers({}))
    for n in names[1:]:         # makes the driver compile whatever each setting needs
        run(settings[n], REPLY_PROMPT, 8)

    long_prompt = STORY * 16
    reply = {n: [] for n in names}
    read = {n: [] for n in names}

    def measure(order):
        # Every setting gets the same prompts in a round, because a draft model guesses some
        # texts better than others. Each round has new ones.
        tag = f"Log {len(reply['now']) + 1}. "
        for n in order:
            reply[n].append(run(settings[n], tag + REPLY_PROMPT, REPLY_TOKENS)["reply"])
            read[n].append(run(settings[n], tag + long_prompt, 1)["prompt"])

    measure(names)
    measure(names[::-1])

    def ratios(rates, n):
        return [x / y for x, y in zip(rates[n], rates["now"])]

    def better(n):
        """Clearly faster in every round, at one thing, and not slower at the other."""
        r, p = ratios(reply, n), ratios(read, n)
        return max(min(r), min(p)) >= GAIN and min(statistics.median(r), statistics.median(p)) >= 2 - GAIN

    # Something that looks faster has to stay faster when measured again.
    if faster := [n for n in names[1:] if better(n)]:
        total += 2 * 2 * (len(faster) + 1)
        for _ in range(2):
            measure(["now", *faster])
        faster = [n for n in faster if better(n)]
    chosen = {k: v for n in faster for k, v in settings[n].items()}
    if chosen:
        total += len(ANSWER_PROMPTS)
        if apart(plain, answers(chosen)) > limit:
            faster, chosen = [], {}
    warning = None
    if drift > limit:
        chosen, warning = dict(PLAIN), "Answers changed with the speedups on, so they are off for this model."

    # Time every step of a short reply. The first run leaves the prompt in the engine's memory.
    run(chosen, REPLY_PROMPT, 1, cache=True)
    tokens = 12
    run(chosen, REPLY_PROMPT, tokens, profile=True, cache=True)
    run(chosen, REPLY_PROMPT, 1)        # a pass without timing makes the engine write the totals
    helps = []
    for n in names[1:]:
        r, p = statistics.median(ratios(reply, n)), statistics.median(ratios(read, n))
        off = n in faster or bool(warning)
        # Small differences, and gains from switching off that did not repeat, are noise.
        shown = [x if abs(x) >= 5 and (x > 0 or off) else 0 for x in
                 (round(100 * (1 / r - 1)), round(100 * (1 / p - 1)))]
        helps.append({"name": n, "reply": shown[0], "prompt": shown[1], "off": off})
    return {"at": time.time(), "reply": round(max(reply["now"]), 1), "prompt": round(max(read["now"])),
            "drift": drift, "rounding": rounding, "switches": chosen, "warning": warning, "speedups": helps,
            "steps": steps(engine.steps_file, tokens)}


def steps(path: Path, tokens: int) -> dict | None:
    """Where the time of a reply goes, from the engine's step timer."""
    try:
        rows = [r.split("\t") for r in path.read_text().splitlines()[1:]]
    except OSError:
        return None
    rows = [(op, name, int(count), int(us)) for op, name, count, _nodes, us in rows]
    whole = sum(r[3] for r in rows)
    if not whole:
        return None
    rows.sort(key=lambda r: -r[3])
    return {
        "per_token": round(sum(r[2] for r in rows) / tokens),
        # Steps this short are mostly the cost of starting them, so combining them would help.
        "short_share": round(100 * sum(r[3] for r in rows if r[3] / r[2] < 40) / whole),
        "top": [{"op": op, "name": name, "per_token": round(count / tokens, 1),
                 "us": round(us / count), "share": round(100 * us / whole, 1)}
                for op, name, count, us in rows[:12]],
    }
