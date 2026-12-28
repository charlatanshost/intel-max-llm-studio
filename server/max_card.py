"""
Live readings from the Intel Max card, read straight from the driver's files.

xpu-smi takes a second or more per call, so it is only used for temperature,
which the driver does not expose, and only from a background thread.
"""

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


def _find() -> Path | None:
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]")):
        if _read(card / "device/vendor") == "0x8086" and \
                int(_read(card / "device/device", "0"), 16) in PONTE_VECCHIO:
            return card
    return None


CARD = _find()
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
    return {
        "pci": (CARD / "device").resolve().name,
        "driver": (CARD / "device/driver").resolve().name,
        "memory_used": used,
        "memory_total": total,
        "power_w": _power(hwmon),
        "power_limit_w": round(limit / 1e6) if limit else None,
        "clock_mhz": _int(CARD / "gt_act_freq_mhz"),
        "clock_max_mhz": _int(CARD / "gt_RP0_freq_mhz"),
        "temp_core": t.get("core"),
        "temp_memory": t.get("mem"),
        "throttled": [f.name.removeprefix("throttle_reason_") for f in gt.glob("throttle_reason_*")
                      if f.name != "throttle_reason_status" and _int(f)],
        "errors": _error_counts(),
        "link": _link(),
    }
