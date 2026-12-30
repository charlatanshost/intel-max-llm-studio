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

mp.SETTINGS = Path("/tmp") / "memory-settings-test.json"
mp.SETTINGS.unlink(missing_ok=True)
assert mp.settings() == {"system_gb": 0, "context": {}}
mp.save(system_gb=10 ** 6)
assert mp.settings()["system_gb"] == mp.largest_limit()
mp.save(model="a", context=50_000), mp.save(model="b", context=60_000), mp.save(model="a", context=0)
assert mp.settings()["context"] == {"b": 60_000}
mp.SETTINGS.write_text("broken")
assert mp.settings()["system_gb"] == 0
mp.SETTINGS.unlink()
print("all passed")
