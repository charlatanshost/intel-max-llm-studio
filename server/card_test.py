"""
"Test my card" on the Card page: runs Intel's own tests (xpu-smi diag) and says what the results mean.

Each test is a run of its own, lightest first, so that the page can show how far it is, the rest can be left out after a
problem, and a computer that freezes leaves behind which test was running.

Intel's levels 2 and 3 are not used, because of their memory error test. It aims for 90% of the card in many pieces. The card counts
memory errors by itself, and those counters are read after every test. The tests of calculation speed and power also take almost all
of the card: 45.6 of 48 GB on a Max 1100. Asking for more than there is has hung its driver for minutes, so nothing else may be on it.
"""

import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

LAST = Path(__file__).with_name("card-test.json")
LIMITS = Path("/usr/lib/xpu-smi/config/diagnostics.conf")
SECONDS = 300               # for one test. They should take far less
# number for --singletest, name, unit in Intel's message, names of the least and the usual value in Intel's list
TESTS = {
    "maths": (7, "Calculations", None, None),
    "memory": (3, "Memory speed", "GBPS", "MEMORY_BANDWIDTH{}_GBPS"),
    "slot": (5, "Slot connection speed (PCIe)", "GBPS", "PCIE_BANDWIDTH{}_GBPS"),
    "speed": (1, "Calculation speed", "GFLOPS", "SINGLE_PRECISION{}_GFLOPS"),
    "power": (6, "Power under full load", "W", "POWER{}STRESS_WATT"),
}
KINDS = {"quick": ("maths",), "full": tuple(TESTS)}


class Busy(RuntimeError):
    """The message is shown to the user."""


def limits(device: str, text: str | None = None) -> dict:
    """Intel's least and usual values for a card, by its device number such as 0x0bda."""
    if text is None:
        try:
            text = LIMITS.read_text()
        except OSError:
            return {}
    found, mine = {}, False
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("NAME"):
            mine = f"[{device.lower()}]" in line.lower()
        elif mine and (m := re.match(r"(\w+)\s*=\s*([\d.]+)$", line)):
            found[m[1]] = float(m[2])
    return found


def understand(out: str) -> tuple[str, str]:
    """("pass" | "fail" | "unknown", Intel's message) from what xpu-smi printed, as JSON or as its table."""
    try:
        said = json.loads(out)
        parts = said.get("component_list") or []
        if not parts:
            return "unknown", str(said.get("error") or "xpu-smi gave no result")
        results, message = [str(p.get("result", "")) for p in parts], " ".join(str(p.get("message", "")) for p in parts)
    except (ValueError, AttributeError, TypeError):
        cells = [line.strip().strip("|").split("|")[-1].strip() for line in out.splitlines() if line.strip().startswith("|")]
        results = [c.removeprefix("Result:").strip() for c in cells if c.startswith("Result:")]
        message = " ".join(c.removeprefix("Message:").strip() for c in cells if not re.match(r"Result|\d+$", c))
        if not results:
            return "unknown", " ".join(out.split())[-300:] or "xpu-smi gave no result"
    words = {re.sub(r"XPUM_DIAG_RESULT_", "", r).lower().rstrip("ed") for r in results}
    state = "fail" if "fail" in words else "pass" if words == {"pass"} else "unknown"
    return state, " ".join(message.split())


def meaning(test: str, state: str, message: str, least: dict) -> dict:
    """{"state": "ok" | "watch" | "bad" | "unknown", "text"}"""
    _, name, unit, key = TESTS[test]
    if not unit:
        text = {"pass": "The card calculates correctly", "fail": "The card gave wrong results or could not finish"}.get(state)
        return {"state": {"pass": "ok", "fail": "bad"}.get(state, "unknown"), "text": text or f"No clear result: {message}"}
    # "Its bandwidth is 25.1 GBPS." The number after "threshold" is the limit, not a reading.
    said = re.sub(r"(?i)threshold\D*[\d.]+ *\w*", "", message)
    # Calculation speed comes without its unit behind it: "Its single-precision GFLOPS is 21874.224."
    m = re.search(rf"(\d+(?:\.\d+)?) ?{unit}\b", said) or re.search(r"\bis (\d+(?:\.\d+)?)", said)
    if not m:
        return {"state": "bad" if state == "fail" else "unknown", "text": f"{'Failed' if state == 'fail' else 'No clear result'}: {message}"}
    show = {"GBPS": lambda v: f"{v:,.0f} GB/s", "GFLOPS": lambda v: f"{v / 1000:,.1f} trillion calculations per second", "W": lambda v: f"{v:,.0f} W"}[unit]
    middle = ("_MIN", "REF_") if test != "power" else ("_MIN_", "REF_")
    low = least.get(key.format(middle[0]))
    usual = least.get("REF_" + key.format("" if test != "power" else "_"))
    text = show(float(m[1])) + (f". Intel expects at least {show(low)}" if low else "") + (f", and usually {show(usual)}" if low and usual else "")
    if state == "pass":
        return {"state": "ok", "text": text}
    if "downgraded" in message.lower():
        if low and float(m[1]) < low / 2:
            return {"state": "bad", "text": text + ". That is far too slow, even for a slot that runs at a lower speed than the card supports"}
        return {"state": "watch", "text": text + ". The card could do more in a faster slot. Loading models takes longer here, replies hardly do"}
    if not low or "invalid threshold" in message.lower():
        return {"state": "unknown", "text": text + ". Intel's list has no value to compare with for this card"}
    return {"state": "bad", "text": text}


class Tester:
    """One test at a time. run(args) starts a program, counters() gives the card's error counters as {name: number}."""

    def __init__(self, counters, log, last: Path = LAST, start=None, seconds: float = SECONDS):
        self._counters, self._log, self._last, self._seconds = counters, log, last, seconds
        self._start = start or (lambda args: subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                              text=True, start_new_session=True))
        self._lock, self._stop, self._proc = threading.Lock(), threading.Event(), None
        self.running = False
        self.state = self._read()

    def _read(self) -> dict | None:
        try:
            d = json.loads(self._last.read_text())
            if not d.get("finished"):
                d["interrupted"] = True         # Studio or the computer stopped in the middle
            return d
        except (OSError, ValueError, AttributeError):
            return None

    def _save(self) -> None:
        # Onto the disk before a test begins: after a freeze, this says which one it was.
        tmp = self._last.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(self.state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self._last)

    def claim(self, kind: str) -> None:
        with self._lock:
            if self.running:
                raise Busy("A test is running already")
            self.running = True
        self._stop.clear()
        self.state = {"kind": kind, "started": time.time(), "tests": [], "now": None, "total": len(KINDS[kind]), "finished": None, "note": None}

    def refuse(self, why: str) -> None:
        """The card was not free after all."""
        self.state.update(finished=time.time(), note=why, now=None)
        self.running = False

    def stop(self) -> None:
        self._stop.set()

    def _one(self, args: list) -> str | None:
        """What the program printed, or None if it had to be stopped."""
        self._proc = proc = self._start(args)
        said = []
        reader = threading.Thread(target=lambda: said.append(proc.stdout.read()), daemon=True)
        reader.start()
        end, asked = time.monotonic() + self._seconds, 0
        while proc.poll() is None:
            now = time.monotonic()
            if asked == 0 and (self._stop.is_set() or now > end):
                self._signal(proc, signal.SIGTERM)
                asked, end = 1, now + 15
            elif asked == 1 and now > end:
                self._signal(proc, signal.SIGKILL)
                asked, self.state["stuck"] = 2, True        # the driver can hold on to it for minutes: wait, and let nothing else start
            time.sleep(0.1)
        self.state.pop("stuck", None)
        reader.join(5)
        return None if asked else "".join(said)

    @staticmethod
    def _signal(proc, what) -> None:
        try:
            os.killpg(proc.pid, what)
        except (ProcessLookupError, PermissionError):
            pass

    def run(self, card: str, least: dict) -> None:
        """All tests of the claimed kind. The caller keeps models away from the card meanwhile."""
        s = self.state
        try:
            before = self._counters()
            for test in KINDS[s["kind"]]:
                if self._stop.is_set():
                    s["note"] = "Stopped by you"
                    break
                number, name = TESTS[test][:2]
                s["now"] = name
                self._save()
                self._log("card", f"card test: {name}")
                t0 = time.time()
                out = self._one(["xpu-smi", "diag", "-d", card, "--singletest", str(number), "-j"])
                if out is None:
                    asked = self._stop.is_set()
                    found = {"state": "unknown", "text": "Stopped by you" if asked else f"No answer after {self._seconds:.0f} seconds, so it was stopped"}
                    s["note"] = "Stopped by you" if asked else "The other tests were left out"
                else:
                    found = meaning(test, *understand(out), least)
                after = self._counters()
                new = {k: v - before.get(k, 0) for k, v in after.items() if v > before.get(k, 0)}
                if new:
                    found = {"state": "bad", "text": f"{found['text']}. The card counted new errors: " + ", ".join(f"{k.replace('_', ' ')} ({v})" for k, v in new.items())}
                    s["note"] = "The other tests were left out"
                s["tests"].append({"name": name, "seconds": round(time.time() - t0), **found})
                if out is None or new:
                    break
                if found["state"] == "bad" and test == "maths" and len(KINDS[s["kind"]]) > 1:
                    s["note"] = "The other tests were left out"
                    break
        except Exception as exc:                                    # noqa: BLE001
            s["note"] = f"The test could not run: {'xpu-smi is not installed' if isinstance(exc, FileNotFoundError) else exc}"
        finally:
            s.update(now=None, finished=time.time())
            self._log("card", f"card test finished: {', '.join(t['name'] + ' ' + t['state'] for t in s['tests']) or s['note']}")
            try:
                self._save()
            finally:
                self.running = False
