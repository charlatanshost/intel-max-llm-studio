"""The card test, with a made-up xpu-smi. Nothing runs on the card. Run: python server/tests/card_test_test.py"""
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import card_test as ct                                            # noqa: E402

CONF = """# comment
NAME = Intel(R) Graphics [0x0bd8]
SINGLE_PRECISION_MIN_GFLOPS = 30000      # GFLOPS
NAME = Intel(R) Graphics [0x0bda]
PCIE_BANDWIDTH_MIN_GBPS = 20             # GBPS
SINGLE_PRECISION_MIN_GFLOPS = 16000      # GFLOPS
POWER_MIN_STRESS_WATT = 240              # W
MEMORY_BANDWIDTH_MIN_GBPS = 560          # GBPS
REF_PCIE_BANDWIDTH_GBPS = 47
REF_SINGLE_PRECISION_GFLOPS = 21840
REF_POWER_STRESS_WATT = 300
REF_MEMORY_BANDWIDTH_GBPS = 690
NAME = Intel(R) Graphics [0x0bdb]
SINGLE_PRECISION_MIN_GFLOPS = 1
"""
least = ct.limits("0x0BDA", CONF)
assert least["SINGLE_PRECISION_MIN_GFLOPS"] == 16000 and len(least) == 8 and ct.limits("0x9999", CONF) == {}


def said(result, message):
    return json.dumps({"component_list": [{"component_type": "x", "result": result, "message": message}], "device_id": 0})


TABLE = """Device Type: GPU
+-----------+--------------------------------------------+
| Device ID | 0                                          |
+-----------+--------------------------------------------+
| Performance Computation | Result: Pass                 |
|           | Message: Pass to check computation performance. |
|           |   Its single-precision GFLOPS is 21000.5 GFLOPS. |
"""
assert ct.understand(said("Pass", "ok")) == ("pass", "ok") and ct.understand(said("Fail", "x"))[0] == "fail"
assert ct.understand(said("XPUM_DIAG_RESULT_PASS", "ok"))[0] == "pass" and ct.understand(said("Unknown", ""))[0] == "unknown"
assert ct.understand(TABLE)[0] == "pass" and "21000.5 GFLOPS" in ct.understand(TABLE)[1]
assert ct.understand('{"error": "device not found", "errno": 3}') == ("unknown", "device not found")
assert ct.understand("Error: Level Zero Initialization Error")[0] == "unknown" and ct.understand("")[0] == "unknown" and ct.understand("[]")[0] == "unknown"


def mean(test, state, text, least=least):
    m = ct.meaning(test, state, text, least)
    return m["state"], m["text"]


assert mean("maths", "pass", "")[0] == "ok" and mean("maths", "fail", "")[0] == "bad" and mean("maths", "unknown", "why")[1].endswith("why")
s, t = mean("speed", *ct.understand(TABLE))
assert s == "ok" and t == "21.0 trillion calculations per second. Intel expects at least 16.0 trillion calculations per second, and usually 21.8 trillion calculations per second"
s, t = mean("memory", "fail", "Fail to check memory bandwidth. Its memory bandwidth is 300.5 GBPS. Threshold is 560 GBPS.")
assert s == "bad" and "300 GB/s" in t and "560" in t and "690" in t
s, t = mean("power", "pass", "Pass to check stress power. Its stress power is 291 W.")
assert s == "ok" and t == "291 W. Intel expects at least 240 W, and usually 300 W", t
s, t = mean("slot", "fail", "Fail to check PCIe bandwidth. Its bandwidth is 25.1 GBPS. Speed on 0000:16:01.0 downgraded to 16 GT/s.")
assert s == "watch" and "Loading models takes longer" in t
s, t = mean("slot", "fail", "Its bandwidth is 3 GBPS. Speed on a downgraded to 2.5 GT/s.")
assert s == "bad" and "far too slow" in t
# What a real Max 1100 said
s, t = mean("speed", "pass", "Pass to check computation performance. Its single-precision GFLOPS is 21874.224.")
assert s == "ok" and t.startswith("21.9 trillion"), (s, t)
assert mean("speed", "fail", "Its single-precision GFLOPS is 9000 GFLOPS. Unconfigured or invalid threshold.", {})[0] == "unknown"
assert mean("speed", "fail", "Threshold is 16000 GFLOPS.") == ("bad", "Failed: Threshold is 16000 GFLOPS."), "a limit is not a reading"

folder = Path(tempfile.mkdtemp())
FAKE = folder / "fake.py"
FAKE.write_text("""import json, sys, time, signal
mode, n = sys.argv[1], sys.argv[sys.argv.index("--singletest") + 1]
if mode == "deaf": signal.signal(signal.SIGTERM, signal.SIG_IGN)
if mode in ("slow", "deaf"): print("starting", flush=True); time.sleep(60)
say = {"7": "fine", "3": "Its memory bandwidth is 690 GBPS.", "5": "Its bandwidth is 25 GBPS.", "1": "Its single-precision GFLOPS is 21000 GFLOPS.", "6": "Its stress power is 290 W."}
print(json.dumps({"component_list": [{"result": "Fail" if mode == "broken" else "Pass", "message": say[n]}]}))
""")
asked, logged, errors = [], [], {}


def tester(mode, seconds=30):
    def start(args):
        asked.append(args)
        if mode == "missing":
            raise FileNotFoundError("xpu-smi")
        return subprocess.Popen([sys.executable, str(FAKE), mode, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    return ct.Tester(lambda: dict(errors), lambda *a: logged.append(a), folder / "last.json", start, seconds)


t = tester("good")
assert t.state is None and not t.running
t.claim("full")
try:
    t.claim("quick")
    raise AssertionError("two at once")
except ct.Busy:
    pass
t.run("1", least)
assert not t.running and t.state["finished"] and [x["state"] for x in t.state["tests"]] == ["ok"] * 5 and t.state["note"] is None, t.state
assert [a[a.index("--singletest") + 1] for a in asked] == ["7", "3", "5", "1", "6"] and all(a[:4] == ["xpu-smi", "diag", "-d", "1"] for a in asked)
assert not any("2" == a[-2] or "-l" in a or "--stress" in a for a in asked), "never the test that fills the card"
assert tester("good").state == t.state and "interrupted" not in tester("good").state

asked.clear(); t = tester("broken"); t.claim("full"); t.run("0", least)
assert len(asked) == 1 and t.state["tests"][0]["state"] == "bad" and "left out" in t.state["note"], "no load on a card that calculates wrongly"
asked.clear(); t = tester("missing"); t.claim("quick"); t.run("0", least)
assert "not installed" in t.state["note"] and not t.running and not t.state["tests"]

# New errors on the card end the test
t = tester("good"); first = iter([{"a": 2}, {"a": 2}, {"a": 5, "hbm_x": 1}]); t._counters = lambda: next(first)
t.claim("full"); t.run("0", least)
assert [x["state"] for x in t.state["tests"]] == ["ok", "bad"] and "a (3), hbm x (1)" in t.state["tests"][1]["text"]

# Stopping, a time limit, and what a freeze leaves behind
t = tester("slow"); t.claim("full"); w = threading.Thread(target=t.run, args=("0", least)); w.start(); time.sleep(0.5)
left = tester("good").state
assert left["interrupted"] and left["now"] == "Calculations" and t.running
t0 = time.time(); t.stop(); w.join(10)
assert not t.running and time.time() - t0 < 5 and t.state["note"] == "Stopped by you" and len(t.state["tests"]) == 1
t = tester("slow", seconds=0.5); t.claim("quick"); t.run("0", least)
assert "No answer" in t.state["tests"][0]["text"] and not t.running
t = tester("good"); t.claim("quick"); t.refuse("not free")
assert not t.running and t.state["note"] == "not free"
print("all passed")
