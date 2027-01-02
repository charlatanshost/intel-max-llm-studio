"""
Decides what goes on the card and what goes in system memory, before a model loads.

By default everything goes on the card, and the context shrinks until it fits. The owner can
allow some system memory, for a longer context or a model larger than the card. The CPU works
on the parts that are there, so replies get slower the more there is.

llama.cpp's llama-fit-params does the arithmetic. It reads the model's header and allocates nothing.
"""

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

import max_card

GB = 1024 ** 3
SETTINGS = Path(__file__).with_name("memory-settings.json")
CARD_RESERVE = 4096         # MiB of the card left free: filling it can hang the driver for minutes
RAM_RESERVE = 8 * GB        # left for the rest of the computer when a model loads
OWNER_RESERVE = 16 * GB     # the limit itself can be at most the installed memory minus this
SMALLEST = 4096             # tokens. A model that does not fit with this context does not fit
OVERFLOW_CONTEXT = 16384    # for a model that needs system memory, unless the owner picks one
# Looped models use the same weights in every loop, and llama.cpp takes them all off the card
# as soon as one loop does not fit.
CARD_ONLY = {"ouro"}
CHATS = (1, 2, 4, 8)        # how many chats a model can be loaded for


class DoesNotFit(RuntimeError):
    """The message is shown to the user."""


def ram_total() -> int:
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def ram_available() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


def largest_limit() -> int:
    """GB."""
    return max(0, (ram_total() - OWNER_RESERVE) // GB)


def settings() -> dict:
    """{"system_gb": how much a model may put in system memory, "context": {model name: tokens},
    "chats": {model name: chats answered at once}, "engine": {model name: "studio" or "vllm"}}"""
    try:
        s = json.loads(SETTINGS.read_text())
        return {"system_gb": max(0, min(largest_limit(), int(s.get("system_gb", 0)))),
                "context": {k: int(v) for k, v in s.get("context", {}).items()},
                "chats": {k: int(v) for k, v in s.get("chats", {}).items() if int(v) in CHATS},
                "engine": {k: v for k, v in s.get("engine", {}).items() if v in ("studio", "vllm")}}
    except (OSError, ValueError, AttributeError, TypeError):
        return {"system_gb": 0, "context": {}, "chats": {}, "engine": {}}


def save(system_gb: int | None = None, model: str | None = None, context: int | None = None,
         chats: int | None = None, engine: str | None = None) -> dict:
    """Change what is given and keep the rest. A context of 0 and the engine "auto" are automatic."""
    s = settings()
    if system_gb is not None:
        s["system_gb"] = max(0, min(largest_limit(), system_gb))
    if model and context is not None:
        s["context"].pop(model, None)
        if context:
            s["context"][model] = max(SMALLEST, context)
    if model and chats is not None:
        s["chats"].pop(model, None)
        if chats in CHATS and chats > 1:
            s["chats"][model] = chats
    if model and engine is not None:
        s["engine"].pop(model, None)
        if engine in ("studio", "vllm"):
            s["engine"][model] = engine
    tmp = SETTINGS.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1))
    os.replace(tmp, SETTINGS)
    return s


def card_free() -> int:
    """MiB free on the card, or 0 if the driver does not say."""
    return max_card.memory_free() // 1024 ** 2


def plan(run, arch: str, trained: int, draft_mb: int, context: int | None, system_gb: int,
         free_mb: int, available: int, chats: int = 1) -> dict:
    """
    The context is shared by all chats. With several chats, args always names one, because the
    engine has to be told each chat's share.

    run(args) returns what llama-fit-params prints. The result has:
      args     for llama-server, or None to let it size the context itself
      system   bytes of system memory used because the card is too small
      draft    whether a draft model still has room
    """
    def measure(args):
        found = [measure_for(n, args) for n in sorted({1, chats})]
        # The planner counts several chats as separate caches, the engine keeps them in one. One chat
        # shows the working memory of that, several show what every chat keeps for itself.
        return [max(x) for x in zip(*(card for card, _ in found))], max(host for _, host in found)

    def measure_for(n, args):
        args = [*args, "-np", str(n)] if n > 1 else args
        rows = {}
        for line in run([*args, "-fitp", "on"]).splitlines():
            name, *numbers = line.split()
            if len(numbers) == 3 and all(n.isdigit() for n in numbers):
                rows[name] = [int(n) for n in numbers]
        host = rows.pop("Host", None)
        if host is None or not rows:
            raise RuntimeError("the memory planner gave no answer")
        card = [sum(x) for x in zip(*rows.values())]
        return card, sum(host)

    most = trained * chats
    wanted = min(max(context, SMALLEST // 2 * chats), most or context) if context else None
    size = wanted or min(SMALLEST * chats, most or SMALLEST * chats)
    (weights, cache, work), always = measure(["-c", str(size), "-ngl", "999"])
    needed = weights + cache + work
    if needed + CARD_RESERVE <= free_mb and chats > 1:
        if not wanted:
            wanted = _largest(lambda c: sum(measure(["-c", str(c), "-ngl", "999"])[0]),
                              size, needed, most, free_mb - CARD_RESERVE)
        return {"args": ["-c", str(wanted), "-ngl", "999"], "system": 0, "draft": False}
    if needed + CARD_RESERVE <= free_mb:
        # A draft model also keeps a cache of the chat, a small part of the main one.
        draft = needed + draft_mb + cache // 5 + CARD_RESERVE <= free_mb
        return {"args": ["-c", str(wanted), "-ngl", "999"] if wanted else None,
                "system": 0, "draft": draft or not wanted}

    what = f"a context of {wanted:,} tokens" if wanted else "this model"
    fewer = ", or fewer chats at once" if chats > 1 else ""
    if chats > 1:
        what += f" with {chats} chats at once"
    if arch in CARD_ONLY:
        raise DoesNotFit(f"{what} does not fit on the card, and this model's loops cannot be split "
                         f"with system memory. Choose a shorter context{fewer}.")
    size = wanted or min(OVERFLOW_CONTEXT * chats, most or OVERFLOW_CONTEXT * chats)
    args = shlex.split(run(["-c", str(size), "--fit-target", str(CARD_RESERVE)]).strip())
    if "-ngl" not in args:
        raise RuntimeError("the memory planner gave no answer")
    card, host = measure(args)
    extra = max(0, host - always) * 1024 ** 2
    if sum(card) + CARD_RESERVE > free_mb + 512:
        raise DoesNotFit(f"{what} does not fit, even with system memory{fewer and '. Choose fewer chats at once'}")
    if extra > system_gb * GB:
        raise DoesNotFit(
            f"{what} needs {extra / GB:.1f} GB of system memory and the limit is {system_gb} GB. "
            "Raise the limit on the Models page" + (" or choose a shorter context" if wanted else "") + f"{fewer}.")
    if host * 1024 ** 2 + RAM_RESERVE > available:
        raise DoesNotFit(f"{what} needs {host / 1024:.1f} GB of system memory in all, and only "
                         f"{available / GB:.1f} GB is free. Close other programs or choose a shorter context{fewer}.")
    return {"args": args, "system": extra, "draft": False}


def longer_step(run, step: int, found: dict, *args, context: int | None, **kw) -> dict | None:
    """The plan for reading `step` tokens at a time, or None if that costs something plan() found room for."""
    try:
        longer = plan(lambda a: run([*a, "-ub", str(step)]), *args, context=context, **kw)
    except (RuntimeError, subprocess.TimeoutExpired):       # it does not fit, or the planner failed
        return None
    if found["system"] or longer["system"] or longer["draft"] != found["draft"]:
        return None
    # A context the owner chose stays as it is. An automatic one becomes slightly shorter.
    return None if context and longer["args"] != found["args"] else longer


def _largest(needs, size: int, needed: int, most: int, room: int) -> int:
    """The most tokens of context that fit in `room` MiB, when `size` tokens take `needed`."""
    step = 1024
    if not most or most <= size:
        return size
    if needs(most) <= room:
        return most
    probe = min(size * 4, most)
    while probe > size and (at := needs(probe)) > room:
        probe = (size + probe) // 2 // step * step
    if probe <= size:
        return size
    per_token = max(at - needed, 1) / (probe - size)
    best = min(most, int(size + (room - needed) / per_token) // step * step)
    while best > probe and needs(best) > room:
        best = int(best * 0.93) // step * step
    return max(best, probe)


def runner(binary: Path, model: Path, setvars: str, env: dict):
    def run(args):
        r = subprocess.run(["bash", "-c", f'source {setvars} >/dev/null 2>&1; exec "$0" "$@"',
                            str(binary), "-m", str(model), "-np", "1", *args],
                           capture_output=True, text=True, timeout=60, env=env)
        if r.returncode:
            # A crash prints a debugger's report around the one line that says why.
            said = [x for x in r.stderr.splitlines() if re.search(r"what\(\):|\berror\b|invalid|unsupported|failed to", x, re.I)
                    and not re.search(r"gdb|debuginfo|bug report|No such file", x)]
            raise RuntimeError("the memory planner failed: " + " ".join(" ".join(said[:3] or [r.stderr[-300:]]).split())[:300])
        return r.stdout
    return run
