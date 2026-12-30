"""
Decides what goes on the card and what goes in system memory, before a model loads.

By default everything goes on the card, and the context shrinks until it fits. The owner can
allow some system memory, for a longer context or a model larger than the card. The CPU works
on the parts that are there, so replies get slower the more there is.

llama.cpp's llama-fit-params does the arithmetic. It reads the model's header and allocates nothing.
"""

import json
import os
import shlex
import subprocess
from pathlib import Path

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
    """{"system_gb": how much a model may put in system memory, "context": {model name: tokens}}"""
    try:
        s = json.loads(SETTINGS.read_text())
        return {"system_gb": max(0, min(largest_limit(), int(s.get("system_gb", 0)))),
                "context": {k: int(v) for k, v in s.get("context", {}).items()}}
    except (OSError, ValueError, AttributeError, TypeError):
        return {"system_gb": 0, "context": {}}


def save(system_gb: int | None = None, model: str | None = None, context: int | None = None) -> dict:
    s = settings()
    if system_gb is not None:
        s["system_gb"] = max(0, min(largest_limit(), system_gb))
    if model:
        s["context"].pop(model, None)
        if context:
            s["context"][model] = max(SMALLEST, context)
    tmp = SETTINGS.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1))
    os.replace(tmp, SETTINGS)
    return s


def card_free() -> int:
    """MiB free on the card, or 0 if the driver does not say."""
    free = []
    for p in Path("/sys/class/drm").glob("card*/lmem_avail_bytes"):
        try:
            free.append(int(p.read_text()))
        except (OSError, ValueError):
            pass
    return max(free, default=0) // 1024 ** 2


def plan(run, arch: str, trained: int, draft_mb: int, context: int | None, system_gb: int,
         free_mb: int, available: int) -> dict:
    """
    run(args) returns what llama-fit-params prints. The result has:
      args     for llama-server, or None to let it size the context itself
      system   bytes of system memory used because the card is too small
      draft    whether a draft model still has room
    """
    def measure(args):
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

    wanted = min(context, trained or context) if context else None
    size = wanted or min(SMALLEST, trained or SMALLEST)
    (weights, cache, work), always = measure(["-c", str(size), "-ngl", "999"])
    needed = weights + cache + work
    if needed + CARD_RESERVE <= free_mb:
        # A draft model also keeps a cache of the chat, a small part of the main one.
        draft = needed + draft_mb + cache // 5 + CARD_RESERVE <= free_mb
        return {"args": ["-c", str(wanted), "-ngl", "999"] if wanted else None,
                "system": 0, "draft": draft or not wanted}

    what = f"a context of {wanted:,} tokens" if wanted else "this model"
    if arch in CARD_ONLY:
        raise DoesNotFit(f"{what} does not fit on the card, and this model's loops cannot be split "
                         "with system memory. Choose a shorter context.")
    size = wanted or min(OVERFLOW_CONTEXT, trained or OVERFLOW_CONTEXT)
    args = shlex.split(run(["-c", str(size), "--fit-target", str(CARD_RESERVE)]).strip())
    if "-ngl" not in args:
        raise RuntimeError("the memory planner gave no answer")
    card, host = measure(args)
    extra = max(0, host - always) * 1024 ** 2
    if sum(card) + CARD_RESERVE > free_mb + 512:
        raise DoesNotFit(f"{what} does not fit, even with system memory")
    if extra > system_gb * GB:
        raise DoesNotFit(
            f"{what} needs {extra / GB:.1f} GB of system memory and the limit is {system_gb} GB. "
            "Raise the limit on the Models page" + (" or choose a shorter context." if wanted else "."))
    if host * 1024 ** 2 + RAM_RESERVE > available:
        raise DoesNotFit(f"{what} needs {host / 1024:.1f} GB of system memory in all, and only "
                         f"{available / GB:.1f} GB is free. Close other programs or choose a shorter context.")
    return {"args": args, "system": extra, "draft": False}


def runner(binary: Path, model: Path, setvars: str, env: dict):
    def run(args):
        r = subprocess.run(["bash", "-c", f'source {setvars} >/dev/null 2>&1; exec "$0" "$@"',
                            str(binary), "-m", str(model), "-np", "1", *args],
                           capture_output=True, text=True, timeout=60, env=env)
        if r.returncode:
            raise RuntimeError("the memory planner failed: " + " ".join(r.stderr.split()[-30:])[:300])
        return r.stdout
    return run
