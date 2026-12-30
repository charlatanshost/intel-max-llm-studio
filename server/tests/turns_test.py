"""Checks who may use the model together. Run: python server/tests/turns_test.py"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from turns import Turns                                           # noqa: E402


def run(jobs):
    ts = [threading.Thread(target=j, daemon=True) for j in jobs]
    [t.start() for t in ts], [t.join(20) for t in ts]
    assert not any(t.is_alive() for t in ts), "somebody waited forever"


turns, now, most, order, lock = Turns(), 0, 0, [], threading.Lock()


def chat(limit):
    def job():
        global now, most
        with turns.chat(limit):
            with lock:
                now += 1; most = max(most, now)
            time.sleep(0.03)
            with lock:
                now -= 1
    return job


def alone():
    with turns.alone():
        assert now == 0, "a chat ran at the same time"
        time.sleep(0.02)
        assert now == 0, "a chat started at the same time"
        order.append("alone")


for limit in (1, 2, 4, 8):
    most = 0
    run([chat(limit)] * 24)
    assert most == limit, (limit, most)
# Each model has its own places.
with turns.chat(1, "a"), turns.chat(1, "b"):
    assert turns.counts() == {"active": 2, "waiting": 0}
run([chat(4), alone] * 30)
assert len(order) == 30 and turns.counts() == {"active": 0, "waiting": 0}

# A task that needs the model alone is not kept waiting by new chats.
stop = time.time() + 1
def busy():
    while time.time() < stop:
        chat(2)()
t0, took = time.time(), []
def late():
    time.sleep(0.1); alone(); took.append(time.time() - t0)
run([busy, busy, busy, late])
assert took[0] < 0.5, took

# An error, or a reply closed from another thread, gives the place back.
def reply():
    with turns.chat(1):
        yield 1
        yield 2
r = reply(); next(r)
assert turns.counts()["active"] == 1
run([r.close])
assert turns.counts()["active"] == 0
try:
    with turns.alone():
        raise ValueError
except ValueError:
    pass
run([chat(1), alone])
print("all passed")
