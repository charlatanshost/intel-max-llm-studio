"""Checks the memory planner against a made-up engine. Run: python server/tests/memory_plan_test.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import memory_plan as mp                                          # noqa: E402

GB = 1024


def engine(weights, per_1k, always=500):
    """llama-fit-params for a model of `weights` MiB and `per_1k` MiB of cache per 1,000 tokens."""
    def run(args):
        ctx = int(args[args.index("-c") + 1])
        cache = ctx * per_1k // 1000
        if "-fitp" not in args:
            over = max(0, weights + cache + 1000 + mp.CARD_RESERVE - 48 * GB)
            return f'-c {ctx} -ngl {over or -1} -ot "blk\\.1\\.(a|b)=CPU"\n'
        ngl = int(args[args.index("-ngl") + 1])
        over = 0 if ngl in (999, -1) else ngl
        return f"SYCL0 {weights - min(over, weights)} {cache - max(0, over - weights)} 1000 \nHost {always + over} 0 0 \n"
    return run


def plan(run, **kw):
    a = dict(arch="qwen3", trained=1_000_000, draft_mb=0, context=None, system_gb=0,
             free_mb=48 * GB, available=50 * mp.GB)
    return mp.plan(run, **{**a, **kw})


def refused(run, **kw):
    try:
        plan(run, **kw)
    except mp.DoesNotFit as exc:
        return str(exc)
    raise AssertionError("was not refused")


small, big = engine(8 * GB, 100), engine(60 * GB, 100)
assert plan(small) == {"args": None, "system": 0, "draft": True}
assert plan(small, system_gb=20)["args"] is None, "a model that fits stays on the card"
p = plan(small, context=100_000)
assert p["args"] == ["-c", "100000", "-ngl", "999"] and p["system"] == 0 and p["draft"]
assert not plan(small, context=340_000, draft_mb=2 * GB)["draft"], "no room for the draft model"
assert "limit is 0 GB" in refused(small, context=600_000)
p = plan(small, context=600_000, system_gb=30)
assert 0 < p["system"] <= 30 * mp.GB and not p["draft"] and p["args"][-1] == "blk\\.1\\.(a|b)=CPU"
assert plan(small, context=5_000_000, system_gb=99, available=999 * mp.GB)["args"][1] == "1000000", "capped"
assert "limit is 0 GB" in refused(big)
assert plan(big, system_gb=30)["args"][1] == str(mp.OVERFLOW_CONTEXT)
assert "is free" in refused(big, system_gb=30, available=20 * mp.GB)
assert "loops" in refused(small, arch="ouro", context=600_000, system_gb=30)
always = engine(8 * GB, 100, always=11 * GB)
assert plan(always, context=600_000, system_gb=30)["system"] == p["system"], "what is always there does not count"

# Several chats: each keeps 50 MiB of its own, and one shared cache needs more working memory than separate ones.
asked = []
def several(args):
    np = int(args[args.index("-np") + 1]) if "-np" in args else 1
    ctx = int(args[args.index("-c") + 1]); asked.append((np, ctx))
    return f"SYCL0 {8 * GB} {ctx * 100 // 1000 + 50 * np} {1000 + (ctx // 500 if np == 1 else 0)} \nHost 500 0 0 \n"
for n in (2, 4, 8):
    p = plan(several, chats=n, draft_mb=100)
    c = int(p["args"][1])
    need = 8 * GB + c * 100 // 1000 + 50 * n + 1000 + c // 500
    room = 48 * GB - mp.CARD_RESERVE
    assert room * 0.9 < need <= room and not p["draft"] and p["args"][2:] == ["-ngl", "999"], (n, c, need, room)
assert plan(several, chats=4, trained=8192)["args"][1] == "32768", "each chat can use what the model was trained for"
assert plan(several, chats=4, context=100_000)["args"][1] == "100000", "the owner's choice is the total"
assert plan(several, chats=8, context=4096)["args"][1] == "16384", "at least 2,048 for each"
assert {np for np, _ in asked} == {1, 2, 4, 8}
assert "fewer chats" in refused(small, arch="ouro", context=600_000, chats=4)
assert "fewer chats" in refused(big, chats=4)

# A longer reading step needs more working memory: 1 MiB per token here.
def stepping(args):
    ub = int(args[args.index("-ub") + 1]) if "-ub" in args else 512
    ctx = int(args[args.index("-c") + 1])
    return f"SYCL0 {8 * GB} {ctx * 100 // 1000} {ub} \nHost 500 0 0 \n"
def longer(run=stepping, step=1024, **kw):
    a = {**dict(arch="qwen4exp", trained=1_000_000, draft_mb=0, context=None, system_gb=0,
                free_mb=48 * GB, available=50 * mp.GB, chats=1), **kw}
    return mp.longer_step(run, step, mp.plan(run, **a), **a), mp.plan(run, **a)
assert longer()[0]["args"] is None, "automatic"
assert longer(context=100_000)[0]["args"][1] == "100000", "the owner's context is kept"
new, old = longer(context=363_000, arch="ouro")
assert old["args"][1] == "363000" and new is None, "fits only with the usual step"
new, old = longer(context=290_000, draft_mb=1300)
assert old["draft"] and new is None, "the draft model keeps its room"
def broken(args):
    if "-ub" in args:
        raise RuntimeError("the memory planner failed")
    return stepping(args)
assert longer(broken)[0] is None, "a planner that fails here does not stop the model from loading"
new, old = longer(chats=4)
assert 0.97 * int(old["args"][1]) < int(new["args"][1]) < int(old["args"][1]), "a slightly shorter automatic context"
assert longer(small, context=600_000, system_gb=30)[0] is None, "not with system memory"

mp.SETTINGS = Path("/tmp") / "memory-settings-test.json"
mp.SETTINGS.unlink(missing_ok=True)
assert mp.settings() == {"system_gb": 0, "context": {}, "chats": {}, "engine": {}}
mp.save(system_gb=10 ** 6)
assert mp.settings()["system_gb"] == mp.largest_limit()
mp.save(model="a", context=50_000), mp.save(model="b", context=60_000), mp.save(model="a", context=0)
assert mp.settings()["context"] == {"b": 60_000}
mp.save(model="b", chats=4), mp.save(model="a", chats=2), mp.save(model="a", chats=1), mp.save(model="c", chats=3)
assert mp.settings()["chats"] == {"b": 4} and mp.settings()["context"] == {"b": 60_000}, "one choice keeps the other"
mp.save(model="b", context=0)
assert mp.settings()["chats"] == {"b": 4} and mp.settings()["context"] == {}
mp.SETTINGS.write_text("broken")
assert mp.settings()["system_gb"] == 0
mp.SETTINGS.unlink()
print("all passed")
