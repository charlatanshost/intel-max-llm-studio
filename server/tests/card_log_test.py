"""Checks the slowdown watch of card-log.py with made-up driver files. Needs no card.

    python3 server/tests/card_log_test.py
"""
import importlib.util
import tempfile
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("card_log", Path(__file__).with_name("card-log.py"))
log = importlib.util.module_from_spec(spec)
spec.loader.exec_module(log)

with tempfile.TemporaryDirectory() as tmp:
    gt, lines = Path(tmp), []
    log.write = lambda kind, text: lines.append(f"{kind} {text}")
    log.card = SimpleNamespace(gt=gt)
    log.card.slowed = lambda: log.Card.slowed(log.card)

    def state(clock, **reasons):
        (gt / "rps_act_freq_mhz").write_text(f"{clock}\n")
        for r in ("prochot", "pl1", "thermal"):
            (gt / f"throttle_reason_{r}").write_text(f"{reasons.get(r, 0)}\n")
        (gt / "throttle_reason_status").write_text(f"{int(any(reasons.values()))}\n")

    w = log.Watch()
    state(0)
    w.look(10.0)
    assert w.summary() == "asleep, slowed 0 times" and not lines
    state(1550)
    w.look(10.1)
    state(1250, prochot=1)
    w.look(10.2)
    state(900, prochot=1)
    w.look(10.3)
    state(1550)
    w.look(10.5)
    assert lines == ["slowed by prochot, 1250 MHz", "normal after 0.3 s, lowest clock 900 MHz"], lines
    assert w.summary() == "900-1550 MHz, slowed 1 times"
    print("ok  a short slowdown is written down once, with its length and lowest clock")

    lines.clear()
    state(1400, pl1=1)
    w.look(20.0)
    state(1300, pl1=1, thermal=1)
    w.look(21.5)
    state(1550)
    w.look(22.0)
    assert [x.split()[0] for x in lines] == ["slowed", "normal", "slowed", "normal"] and "pl1,thermal" in lines[2]
    print("ok  a change of reason is a new entry")

    lines.clear()
    w.summary()
    for i in range(40):
        state(1250 if i % 2 else 1550, prochot=i % 2)
        w.look(30 + i / 10)
    assert len(lines) <= 10 and w.summary().endswith("slowed 20 times"), (len(lines), lines)
    print("ok  a flood is counted but not all written")

gb = 2 ** 30
assert log.heat_due(9 * gb, True, 61)
assert not log.heat_due(9 * gb, False, 61), "a loaded but sleeping card would be woken"
assert not log.heat_due(gb // 2, True, 61), "Studio without a model counted as in use"
assert not log.heat_due(9 * gb, True, 30)
print("ok  the temperature is only read while a model is working")
