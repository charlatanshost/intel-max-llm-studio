"""Checks the speed check's decisions with a simulated engine. Needs no GPU."""
import contextlib
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import speedcheck as s  # noqa: E402


class Fake:
    """slow: switches that make the model faster when off. wrong: those that spoil answers when on
    (or, with wrong_off, when off)."""
    switches, steps_file = {}, Path("/nonexistent")

    def __init__(self, slow=(), wrong=(), wrong_off=(), noise=0.02):
        self.slow, self.wrong, self.wrong_off, self.noise = slow, wrong, wrong_off, noise
        self.random = random.Random(1)

    def set_switches(self, switches, profile=False):
        self.now = switches

    def complete(self, prompt, tokens, probs=0, cache=False):
        speed = 1 + 0.15 * sum(k in self.now for k in self.slow)
        bad = any(k not in self.now for k in self.wrong) or any(k in self.now for k in self.wrong_off)
        p = 0.6 if bad else 0.9 + 0.005 * len(self.now) / 6
        words = [{"id": 1, "p": {1: p, 2: 0.95 - p, 3: 0.01}}] * tokens
        rate = lambda: 100 * speed * (1 + self.random.uniform(-self.noise, self.noise))  # noqa: E731
        return {"words": words, "reply": rate(), "prompt": rate()}


def result(**kw):
    return s.check(Fake(**kw), contextlib.nullcontext, lambda done, total: None)


BIAS, WIDE = "GGML_SYCL_FA_BIAS", "GGML_SYCL_MMVQ_WIDE"
r = result()
assert r["switches"] == {} and not r["warning"], r
r = result(slow=[WIDE])
assert r["switches"] == {WIDE: 0} and not r["warning"], r
r = result(wrong=[BIAS])
assert r["switches"] == s.PLAIN and r["warning"], r
r = result(slow=[WIDE], wrong_off=[WIDE])       # everything off is wrong here, so on looks wrong
assert r["warning"], r
kept = sum(result(noise=0.06)["switches"] == {} for _ in range(20))
assert kept == 20, kept
print("all passed")
