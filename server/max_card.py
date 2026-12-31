"""
Live readings from the Intel Max card, read straight from the driver's files.

xpu-smi takes a second or more per call, so it is only used for temperature,
which the driver does not expose, and only from a background thread.
"""

import os
import pwd
import re
import threading
import time
from pathlib import Path

PONTE_VECCHIO = range(0x0BD0, 0x0BE0)


def _read(path: Path, default=None):
    try:
        return path.read_text().strip()
    except OSError:
        return default


def _int(path: Path):
    try:
        return int(_read(path, ""))
    except ValueError:
        return None


def _find(pci: str | None = None) -> Path | None:
    """The Max card at this PCI address, or the first one."""
    cards = [c for c in sorted(Path("/sys/class/drm").glob("card*"))
             if c.name[4:].isdigit() and _read(c / "device/vendor") == "0x8086"
             and int(_read(c / "device/device", "0"), 16) in PONTE_VECCHIO]
    return next((c for c in cards if (c / "device").resolve().name == pci), cards[0] if cards else None)


CARD = _find()
NAME = "Intel Max"          # the short name for the pages, set by use()
_limit = None               # bytes the engine's device has, set by use()


def pci_address(uuid: str) -> str | None:
    """Intel's device UUIDs hold the vendor, model, revision and PCI address."""
    try:
        b = bytes.fromhex(str(uuid).replace("-", ""))
    except ValueError:
        return None
    if len(b) != 16 or b[:2] != b"\x86\x80":
        return None
    return f"{b[7] << 8 | b[6]:04x}:{b[8]:02x}:{b[9]:02x}.{b[10]:x}"


def choose(devices) -> int:
    """Which of the devices to run on: the first Max card, never another Intel GPU next to it.
    A card with two halves can be listed as two devices. Models then use the first half."""
    return next((i for i, d in enumerate(devices) if d.device_id in PONTE_VECCHIO), 0)


def intel_gpus() -> int:
    """How many Intel GPUs of any kind the kernel shows."""
    return sum(_read(c / "device/vendor") == "0x8086" for c in Path("/sys/class/drm").glob("card*")
               if c.name[4:].isdigit())


def selector(uuid: str, uuid_at, most: int = 16) -> int | None:
    """The number this device has for the engine. uuid_at(i) gives the ID of device i, or nothing."""
    for i in range(most):
        found = uuid_at(i)
        if found == uuid:
            return i
        if not found and i:
            break
    return None


def short_name(name: str) -> str:
    """'Intel(R) Data Center GPU Max 1100' becomes 'Max 1100'."""
    m = re.search(r"\bMax \d{4}\w*", name or "")
    return m[0] if m else "Intel Max"


def use(device) -> None:
    """Read the sensors and memory of the card this device is on."""
    global CARD, NAME, _limit
    if device.device_id in PONTE_VECCHIO:
        CARD = _find(pci_address(device.uuid))
    NAME, _limit = short_name(device.name), device.total_memory


def memory_free() -> int:
    """Bytes free on the card, or 0 if the driver does not say. Never more than the engine's
    device has: the driver counts both halves of a card with two."""
    free = _int(CARD / "lmem_avail_bytes") if CARD else None
    if free is None:
        return 0
    return min(free, _limit) if _limit else free


def smi_id(listing: str) -> str:
    """xpu-smi's number for this card, from the text of `xpu-smi discovery`."""
    if CARD:
        pci, number = (CARD / "device").resolve().name, "0"
        for line in listing.splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells[0].isdigit():
                number = cells[0]
            if len(cells) > 1 and cells[1].lower() == f"pci bdf address: {pci}":
                return number
    return "0"


_energy: dict = {}
_errors = {"at": 0.0, "value": None}
_temps = {"at": 0.0, "value": {}, "busy": False}
_lock = threading.Lock()


def _hwmon() -> Path | None:
    return next((h for h in CARD.glob("device/hwmon/hwmon*") if _read(h / "name") == "i915"), None)


def _power(hwmon: Path | None):
    """Average watts since the last reading, from the card's energy counter."""
    joules = _int(hwmon / "energy1_input") if hwmon else None
    if joules is None:
        return None
    now = time.monotonic()
    with _lock:
        if not _energy:
            _energy.update(at=now, uj=joules, watts=None)
        elif now - _energy["at"] >= 1:
            if joules >= _energy["uj"]:
                _energy["watts"] = round((joules - _energy["uj"]) / 1e6 / (now - _energy["at"]))
            _energy.update(at=now, uj=joules)
        return _energy["watts"]


def _error_counts():
    """Every hardware error counter that is not zero, or None if unavailable."""
    if time.time() - _errors["at"] > 10:
        folder = CARD / "gt/gt0/error_counter"
        counts = {f.name: _int(f) for f in folder.glob("*") if not f.name.endswith("_info")} \
            if folder.is_dir() else {}
        _errors.update(at=time.time(), value={k: v for k, v in counts.items() if v} if counts else None)
    return _errors["value"]


def _temperature(reader, busy: bool) -> dict:
    """The last temperatures; a stale reading starts a refresh in the background.
    Each xpu-smi call wakes an idle card, so ask rarely when nothing is loaded."""
    with _lock:
        if time.time() - _temps["at"] > (6 if busy else 60) and not _temps["busy"]:
            _temps["busy"] = True

            def work():
                try:
                    _temps["value"] = reader()
                finally:
                    _temps.update(at=time.time(), busy=False)
            threading.Thread(target=work, daemon=True).start()
    return _temps["value"]


def _link() -> dict | None:
    """The slot link. The GPU itself sits behind a bridge on the card and always
    claims 2.5 GT/s x1, so read the first Intel device below the root port."""
    chain = [p for p in (CARD / "device").resolve().parents if (p / "current_link_speed").exists()]
    if len(chain) < 2:
        return None
    top = chain[-2]
    return {k: _read(top / f) for k, f in (
        ("speed", "current_link_speed"), ("max_speed", "max_link_speed"),
        ("width", "current_link_width"), ("max_width", "max_link_width"))}


def _bus_errors() -> dict | None:
    """PCIe errors since startup, of every step between the card and the processor. None if the computer does not count them."""
    total, seen = {"correctable": 0, "nonfatal": 0, "fatal": 0}, False
    device = (CARD / "device").resolve()
    for step in (device, *device.parents):
        for kind in total:
            if m := re.search(r"^TOTAL_\w+ (\d+)$", _read(step / f"aer_dev_{kind}", ""), re.M):
                total[kind] += int(m[1])
                seen = True
    return total if seen else None


def counters() -> dict:
    """All error counters now, of the card and of its slot connection."""
    _errors["at"] = 0.0
    return {**(_error_counts() or {}), **{f"slot_{k}": v for k, v in (_bus_errors() or {}).items() if v}}


def number() -> str:
    """The kind of card as its device number, such as 0x0bda."""
    return _read(CARD / "device/device", "") if CARD else ""


# Where a Max 1100 starts to slow down, in Celsius, as xpu-smi gives it.
HOT = {"core": 105, "memory": 85}
POWER = {"pl1", "pl2", "pl4", "ratl"}       # at these limits it is only working hard


def health(card: dict) -> dict:
    """What the readings mean: {"state": "ok" | "watch" | "bad" | "unknown", "checks": [{"state", "text"}]}"""
    checks = []

    def say(state, text):
        checks.append({"state": state, "text": text})

    def named(counts):
        most = sorted(counts.items(), key=lambda c: -c[1])
        return ", ".join(f"{k.replace('_', ' ')} ({v:,})" for k, v in most[:4]) + (f" and {len(most) - 4} more kinds" if len(most) > 4 else "")

    # The driver's file device_memory_health is of no use: its code says "OK" whatever happens. The counters are real.
    errors = card["errors"]
    if errors is None:
        say("unknown", "The driver does not count hardware errors")
    else:
        restarts = {k: v for k, v in errors.items() if k.startswith(("driver_", "engine_reset", "eu_attention"))}
        fixed = {k: v for k, v in errors.items() if re.search(r"(^|_)correctable", k)}
        worse = {k: v for k, v in errors.items() if k not in restarts and k not in fixed}
        for what, mine in (("memory", lambda k: k.startswith("hbm_")), ("chip", lambda k: not k.startswith("hbm_"))):
            bad, ok = ({k: v for k, v in d.items() if mine(k)} for d in (worse, fixed))
            if bad:
                say("bad", f"Errors in the {what} since startup that could not be corrected: {named(bad)}")
            if ok:
                say("watch", f"Errors in the {what} since startup that the card corrected itself: {named(ok)}")
            if not bad and not ok:
                say("ok", f"No errors in the {what} since startup")
        if restarts:
            say("watch", f"The driver had trouble with the card since startup, for example when a program crashed: {named(restarts)}")
    bus = card["bus_errors"]
    if bus is None:
        say("unknown", "This computer does not count errors of the slot connection")
    elif bus["fatal"] or bus["nonfatal"]:
        say("bad", f"Errors of the slot connection (PCIe) since startup: {bus['fatal']} fatal, {bus['nonfatal']} others that were not corrected")
    elif bus["correctable"]:
        say("watch", f"The slot connection (PCIe) corrected {bus['correctable']:,} errors since startup. A few are harmless")
    else:
        say("ok", "No errors of the slot connection (PCIe) since startup")
    temps = {k: card[f"temp_{k}"] for k in HOT if card[f"temp_{k}"] is not None}
    hot, warm = [k for k, t in temps.items() if t >= HOT[k]], [k for k, t in temps.items() if HOT[k] - 5 <= t < HOT[k]]
    if not temps:
        say("unknown", "The temperature is not known. deploy/README.md says how to allow reading it" if card.get("temp_asked", True) else "Reading the temperature")
    elif hot:
        say("bad", f"Too hot: {' and '.join(f'{k} {temps[k]:.0f} °C' for k in hot)}. The card slows down from {' and '.join(f'{HOT[k]} °C' for k in hot)}. Check its cooling")
    elif warm:
        say("watch", f"Almost too hot: {' and '.join(f'{k} {temps[k]:.0f} °C' for k in warm)}. The card slows down from {' and '.join(f'{HOT[k]} °C' for k in warm)}")
    else:
        say("ok", "The temperature is fine")
    slow, other = card["throttled"], [t for t in card["throttled"] if t not in POWER]
    if other:
        say("watch", f"The card is slowing itself down: {', '.join(other).replace('_', ' ')}")
    else:
        say("ok", "At its power limit, which is normal under full load" if slow else "Not slowed down")
    states = [c["state"] for c in checks]
    return {"state": "bad" if "bad" in states else "watch" if "watch" in states else "unknown" if errors is None else "ok", "checks": checks}


def _parent(pid: int) -> int:
    try:
        return int((_read(Path(f"/proc/{pid}/stat"), "").rsplit(")", 1)[-1].split() or [0, 0])[1])
    except (ValueError, IndexError):
        return 0


def programs(own: int = 0) -> list[dict] | None:
    """Every program that has the card open, the largest first: {pid, name, user, memory, ours}. Memory is what is on the card
    now, counted for the program that made it, so that shared memory is not counted twice. ours: this server and what it started."""
    folder = CARD / "clients" if CARD else None
    if not folder or not folder.is_dir():
        return None
    found = {}
    for c in folder.glob("*"):
        try:
            pid = int(_read(c / "pid", "").strip("<>"))         # <1234> while it closes
        except ValueError:
            continue
        sizes = c / "total_device_memory_buffer_objects"
        size = _int(sizes / "prelim_resident_created_bytes")
        p = found.setdefault(pid, {"pid": pid, "name": _read(c / "name", "").strip("<>") or "?", "memory": 0})
        p["memory"] += (_int(sizes / "created_bytes") if size is None else size) or 0
    for pid, p in found.items():
        up, steps = pid, 0
        while up > 1 and up != own and steps < 20:
            up, steps = _parent(up), steps + 1
        p["ours"] = bool(own) and up == own
        try:
            p["user"] = pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name
        except (OSError, KeyError):
            p["user"] = None
    return sorted(found.values(), key=lambda p: (-p["memory"], p["pid"]))


def read(temps) -> dict | None:
    """Everything the Card page shows. temps() returns {"core": .., "mem": ..}."""
    if CARD is None:
        return None
    hwmon = _hwmon()
    total, free = _int(CARD / "lmem_total_bytes"), _int(CARD / "lmem_avail_bytes")
    limit = _int(hwmon / "power1_max") if hwmon else None
    used = total - free if total and free is not None else None
    t = _temperature(temps, (used or 0) > 1e9)
    gt = CARD / "gt/gt0"
    card = {
        "name": NAME,
        "pci": (CARD / "device").resolve().name,
        "driver": (CARD / "device/driver").resolve().name,
        "memory_used": used,
        "memory_total": total,
        "power_w": _power(hwmon),
        "power_limit_w": round(limit / 1e6) if limit else None,
        "clock_mhz": _int(CARD / "gt_act_freq_mhz"),
        "clock_max_mhz": _int(CARD / "gt_RP0_freq_mhz"),
        "temp_asked": bool(_temps["at"]),
        "temp_core": t.get("core"),
        "temp_memory": t.get("mem"),
        "throttled": [f.name.removeprefix("throttle_reason_") for f in gt.glob("throttle_reason_*")
                      if f.name != "throttle_reason_status" and _int(f)],
        "errors": _error_counts(),
        "bus_errors": _bus_errors(),
        "link": _link(),
    }
    return {**card, "health": health(card), "programs": programs(os.getpid())}
