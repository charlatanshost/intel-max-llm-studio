#!/usr/bin/env python3
"""Writes down what the Max card and Studio are doing, so that a freeze leaves a trace.

    card-log.py                 log every 5 seconds until stopped
    card-log.py run COMMAND...  save the command to the log, then run it
    card-log.py show [LINES]    print the end of the log

In between it checks ten times a second whether the card is being slowed down, and writes a line
when that starts and ends.

Every line is forced onto the disk before the next one starts. It runs no model and changes no
setting. The numbers come from files the driver provides. Only the card's temperature needs
xpu-smi, which wakes the card, so it is read once a minute and only while a model is working.
--no-temperature turns that off.
"""

import glob
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

LOG = Path(os.environ.get("CARD_LOG", Path(__file__).resolve().parents[1] / "card.log"))
STUDIO = "http://127.0.0.1:8001/admin/events"
LIMIT = 20_000_000          # then the log starts over and one older part is kept
EVERY = 5                   # seconds
FAST = 0.1                  # seconds between checks for a slowdown
IN_USE = 2 ** 30            # memory taken before a model counts as loaded; Studio alone keeps 0.5 GB

_lock = threading.Lock()


def write(kind: str, text: str) -> None:
    line = f"{time.strftime('%F %T')} {kind:<8} {' '.join(text.split())[:1500]}\n"
    with _lock:
        try:
            if LOG.stat().st_size > LIMIT:
                os.replace(LOG, LOG.with_name(LOG.name + ".1.log"))
        except OSError:
            pass
        fd = os.open(LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o640)
        try:
            os.write(fd, line.encode())
            os.fsync(fd)
        finally:
            os.close(fd)


def read(path) -> str:
    try:
        return Path(path).read_text().strip()
    except (OSError, ValueError):
        return "?"


def number(path) -> int | None:
    text = read(path)
    return int(text) if text.lstrip("-").isdigit() else None


def find_card() -> Path | None:
    """The first Intel card with memory of its own. Its number can change at every boot."""
    for p in sorted(glob.glob("/sys/class/drm/card*/lmem_total_bytes")):
        card = Path(p).parent
        if read(card / "device/vendor") == "0x8086":
            return card
    return None


class Card:
    def __init__(self, path: Path):
        self.path, self.gt = path, path / "gt/gt0"
        self.total = number(path / "lmem_total_bytes") or 0
        self.energy = next((h / "energy1_input" for h in path.glob("device/hwmon/hwmon*")
                            if read(h / "name") == "i915"), None)
        self.last = None
        # The card, and every bridge between it and the processor.
        parts = (path / "device").resolve().parts
        self.pcie = [Path(*parts[:i + 1]) for i in range(len(parts)) if parts[i].count(":") == 2]

    def used(self) -> int:
        free = number(self.path / "lmem_avail_bytes")
        return self.total - free if free is not None else 0

    def watts(self) -> str:
        now, energy = time.monotonic(), number(self.energy) if self.energy else None
        last, self.last = self.last, (now, energy)
        if energy is None or not last or last[1] is None or energy < last[1]:
            return "?"
        return f"{(energy - last[1]) / 1e6 / (now - last[0]):.0f}"

    def errors(self) -> dict:
        """Every error counter that is not zero, on the card and along the PCIe path."""
        out = {}
        for p in self.gt.glob("error_counter/*"):
            if not p.name.endswith("_info") and (n := number(p)):
                out[p.name] = n
        for d in self.pcie:
            for kind in ("fatal", "nonfatal", "correctable"):
                n = read(d / f"aer_dev_{kind}").split()[-1:]
                if n and n[0].isdigit() and int(n[0]):
                    out[f"{d.name}/{kind}"] = int(n[0])
        return out

    def slowed(self) -> list[str]:
        """Why the card is being slowed down. The status file says whether there is any reason."""
        if not number(self.gt / "throttle_reason_status"):
            return []
        return sorted(p.name[16:] for p in self.gt.glob("throttle_reason_*")
                      if not p.name.endswith("_status") and number(p)) or ["unknown"]

    def link(self) -> str:
        # The first device below the processor's port is the card's real link.
        d = self.pcie[1] if len(self.pcie) > 1 else self.pcie[-1]
        return f"{read(d / 'current_link_speed').split()[0]}x{read(d / 'current_link_width')}"


class Watch(threading.Thread):
    """Catches slowdowns too short for the normal lines, and the clock's range between them."""

    def __init__(self):
        super().__init__(daemon=True)
        self.count, self.clocks = 0, []
        self.reasons, self.began, self.lowest = [], 0.0, None
        self.written = 0.0

    def look(self, now: float) -> None:
        reasons, clock = card.slowed(), number(card.gt / "rps_act_freq_mhz")
        if clock:                       # 0 while the card sleeps
            self.clocks.append(clock)
            self.lowest = min(self.lowest or clock, clock)
        if reasons == self.reasons:
            return
        if self.reasons:
            # A flood of short ones is only counted, to spare the disk.
            if self.written == self.began:
                write("normal", f"after {now - self.began:.1f} s, lowest clock {self.lowest or '?'} MHz")
        if reasons:
            self.count += 1
            self.lowest = clock or None
            if now - self.written >= 1:
                self.written = now
                write("slowed", f"by {','.join(reasons)}, {clock} MHz")
        self.reasons, self.began = reasons, now

    def summary(self) -> str:
        clocks, self.clocks = self.clocks, []
        count, self.count = self.count, 0
        return (f"{min(clocks)}-{max(clocks)} MHz" if clocks else "asleep") + f", slowed {count} times"

    def run(self) -> None:
        while True:
            self.look(time.monotonic())
            time.sleep(FAST)


def heat_due(used: int, awake: bool, since: float) -> bool:
    """Whether to read the temperature: never when that would wake a sleeping card."""
    return used > IN_USE and awake and since > 60


def card_users() -> dict[int, str]:
    """This user's programs that have the card open."""
    out = {}
    nodes = {os.path.realpath(p) for p in glob.glob("/dev/dri/by-path/*")
             if card and card.pcie[-1].name in p}
    for proc in glob.glob("/proc/[0-9]*"):
        try:
            if any(os.readlink(f) in nodes for f in glob.glob(proc + "/fd/*")):
                words = Path(proc, "cmdline").read_bytes().decode(errors="replace").split("\0")
                if len(words) > 1 and "/compile_worker/" in words[1]:
                    continue            # PyTorch starts dozens of these helpers
                out[int(proc[6:])] = " ".join([os.path.basename(words[0]), *words[1:]])[:300]
        except OSError:
            continue                    # ended, or belongs to somebody else
    return out


def temperature() -> str:
    try:
        out = subprocess.run(["sudo", "-n", "/usr/bin/xpu-smi", "dump", "-d", "0", "-m", "3,4", "-n", "1"],
                             capture_output=True, text=True, timeout=10).stdout
        core, memory = [v.strip() for v in out.strip().splitlines()[-1].split(",")][2:4]
        return f"core {float(core):.0f} C, memory {float(memory):.0f} C"
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return "not available"


def follow_kernel() -> None:
    """Copy the kernel's messages about the card and the hardware."""
    words = ("i915", "hardware error", "pcie", "aer:", "mce:", "iommu", "dmar", "bug:", "oops", "hung", "rip:")
    try:
        p = subprocess.Popen(["journalctl", "-k", "-f", "-n", "0", "-o", "cat"], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return
    for line in p.stdout:
        if any(w in line.lower() for w in words) and "lockdown" not in line.lower():
            write("kernel", line)


def studio_events(since: float) -> tuple[float, list[str]]:
    try:
        with urllib.request.urlopen(STUDIO, timeout=2) as r:
            events = [e for e in json.load(r)["events"] if e["at"] > since]
    except (OSError, ValueError, KeyError):
        return since, []
    return max([since, *(e["at"] for e in events)]), [f"{e['kind']}: {e['text']}" for e in events]


def log_forever(temperatures: bool) -> None:
    write("start", f"kernel {os.uname().release}, card {card.pcie[-1].name}, "
                   f"MGLRU {read('/sys/kernel/mm/lru_gen/enabled')}, up {read('/proc/uptime').split()[0]} s")
    threading.Thread(target=follow_kernel, daemon=True).start()
    watch = Watch()
    watch.start()
    cpu = next((Path(p).parent for p in glob.glob("/sys/class/hwmon/hwmon*/name") if read(p) == "coretemp"), None)
    seen, users, errors, warm = time.time() - 60, {}, None, 0.0
    while True:
        t0 = time.monotonic()
        seen, events = studio_events(seen)
        for text in events:
            write("studio", text)
        now = card_users()
        for pid in now.keys() - users.keys():
            write("opened", f"{pid} {now[pid]}")
        for pid in users.keys() - now.keys():
            write("closed", f"{pid} {users[pid]}")
        users = now
        if (found := card.errors()) != errors:
            write("errors", json.dumps(found) if found else "none")
            errors = found
        used = card.used()
        ram = {k: v for k, v in (s.split(":") for s in read("/proc/meminfo").splitlines())}
        heat = number(cpu / "temp1_input") if cpu else None
        awake = bool(watch.clocks)
        write("card", f"{used / 2 ** 30:.1f} GB used, {card.watts()} W, "
                      f"{watch.summary()}, link {card.link()}, "
                      f"computer {int(ram['MemAvailable'].split()[0]) / 2 ** 20:.0f} GB free, "
                      f"cpu {heat // 1000 if heat else '?'} C")
        if temperatures and heat_due(used, awake, t0 - warm):
            warm = t0
            write("heat", temperature())
        time.sleep(max(0.5, EVERY - (time.monotonic() - t0)))


card = None
if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["show"]:
        print("".join(LOG.read_text().splitlines(True)[-int(args[1] if len(args) > 1 else 40):]), end="")
    elif args[:1] == ["run"] and len(args) > 1:
        write("run", " ".join(args[1:]))
        code = subprocess.run(args[1:]).returncode
        write("ended", f"exit {code}: {' '.join(args[1:])}")
        sys.exit(code)
    elif args in ([], ["--no-temperature"]):
        found_card = find_card()
        if not found_card:
            sys.exit("No Intel card with its own memory was found.")
        card = Card(found_card)
        try:
            log_forever(not args)
        except KeyboardInterrupt:
            write("stop", "stopped by hand")
    else:
        sys.exit(__doc__)
