"""Checks the swarm with a made-up model. Run: python server/tests/swarm_test.py"""
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import swarm                                                      # noqa: E402


def count(text):
    return len(text) // 4


class Model:
    """Plans `parts` parts, answers with the title of the part. `bad` parts fail."""

    def __init__(self, parts=3, bad=(), plan=None, slow=0.02, answer="Result of {}"):
        self.parts, self.bad, self.plan, self.slow, self.answer = parts, bad, plan, slow, answer
        self.now = self.most = 0
        self.lock, self.asked, self.used, self.stopped = threading.Lock(), [], [], 0

    def __call__(self, messages, stop, max_tokens, schema, model=""):
        with self.lock:
            self.now += 1; self.most = max(self.most, self.now); self.asked.append((messages, max_tokens, schema)); self.used.append(model)
        try:
            text = messages[-1]["content"]
            if schema:
                out = self.plan if self.plan is not None else json.dumps(
                    {"tasks": [{"title": f"P{i}", "task": f"Do {i}"} for i in range(self.parts)]})
            elif "Your part: " in text:
                title = text.split("Your part: ")[1].split("\n")[0]
                if title in self.bad:
                    raise RuntimeError("boom")
                out = self.answer.format(title)
            else:
                out = "Final"
            yield "progress", 50
            for i in range(0, len(out), 40):
                time.sleep(self.slow)
                if stop.is_set():
                    self.stopped += 1
                    return
                yield "text", out[i:i + 40]
            yield "done", {"tokens": count(out), "speed": 50, "reason": "length" if not out else "stop"}
        finally:
            with self.lock:
                self.now -= 1


def go(model, job="Write a guide", workers=4, context=16384, **kw):
    ev = list(swarm.run(job, workers, context, model, count, **kw))
    return ev, [e for e in ev if e["type"] == "error"]


m = Model(); ev, bad = go(m)
assert not bad and ev[-1]["type"] == "end" and m.most == 3, ev
assert [t["title"] for e in ev if e["type"] == "plan" for t in e["tasks"]] == ["P0", "P1", "P2"]
assert "".join(e["text"] for e in ev if e["type"] == "text" and e["id"] == "final") == "Final"
last = m.asked[-1][0][-1]["content"]
assert last.index("Result of P0") < last.index("Result of P1") < last.index("Result of P2"), "in the order of the plan"
assert m.asked[0][2]["properties"]["tasks"]["maxItems"] == 4

m = Model(bad=("P1",)); ev, bad = go(m)
assert not bad and [e["id"] for e in ev if e["type"] == "failed"] == [1] and "P1" in m.asked[-1][0][-1]["content"].split("failed")[1]
ev, bad = go(Model(bad=("P0", "P1", "P2"))); assert bad and ev[-1]["type"] == "error"
for junk in ("no plan", "{}", '{"tasks": []}', '{"tasks": [3]}', '{"tasks": "x"}', '{"tasks": [{"title": "", "task": ""}]}', ""):
    ev, bad = go(Model(plan=junk)); assert not bad and any(e["type"] == "note" for e in ev), junk
ev, bad = go(Model(), plan_only=True); assert ev[-1]["type"] == "plan"
m = Model(); ev, bad = go(m, tasks=[{"title": "Mine", "task": "x"}, {"title": "", "task": ""}])
assert not bad and len(m.asked) == 2 and "Result of Mine" in m.asked[-1][0][-1]["content"], "an edited plan is used as it is"
assert go(Model(), job="  ")[1] and go(Model(), job="word " * 20000)[1]
m = Model(); go(m, context=8192)
assert "Stay under 750 words" in m.asked[1][0][0]["content"] and "Stay under 1350 words" in m.asked[-1][0][0]["content"], m.asked[1]


class Cut(Model):
    def __call__(self, *a):
        for kind, item in super().__call__(*a):
            yield kind, {**item, "reason": "length"} if kind == "done" and not a[3] else item


m = Cut(); ev, bad = go(m); assert not bad and m.asked[-1][0][-1]["content"].count("cut off here") == 3
ev, bad = go(Model(answer=""));  assert bad and "gave no answer" not in bad[0]["error"]

m = Model(); ev, bad = go(m, review=True)
assert not bad and [e["id"] for e in ev if e["type"] == "done"][-2:] == ["review", "final"] and len(m.asked) == 6
assert "reviewer" not in m.asked[-2][0][-1]["content"] and "wrote:\nFinal\n" in m.asked[-1][0][-1]["content"]


class NoReview(Model):
    def __call__(self, messages, *a):
        if "only look for mistakes" in messages[0]["content"]:
            raise RuntimeError("boom")
        yield from super().__call__(messages, *a)


m = NoReview(); ev, bad = go(m, review=True)
assert not bad and ev[-1]["type"] == "end" and "reviewer" not in m.asked[-1][0][-1]["content"], "a failed review is left out"

# Roles: the planner may only use these, and each asks its own model.
TEAM = {"name": " My  team ", "roles": [{"name": "Cook", "instructions": "Use metric units.", "model": "small"}, {"name": "Critic"}, {"name": "Cook"},
                                   {"name": " "}, 3], "planner": {"model": "large"}, "checker": {"model": "large", "instructions": "Write in Dutch."},
        "worker": {"model": "third"}}
team = swarm.clean_team(TEAM)
assert team["name"] == "My team" and [r["name"] for r in team["roles"]] == ["Cook", "Critic"] and team["worker"]["model"] == "small"
assert swarm.clean_team(team) == team and swarm.clean_team(None)["roles"] == [] and swarm.clean_team({"roles": 5, "planner": 5})["roles"] == []
assert swarm.models_of(team, "main", 4, False) == {"large": 1, "small": 4, "main": 4}
assert swarm.models_of(team, "main", 4, True) == {"large": 1, "main": 4, "small": 4}
assert swarm.models_of(swarm.clean_team(None), "main", 4, True) == {"main": 4}
plan = json.dumps({"tasks": [{"role": "Cook", "title": "P0", "task": "a"}, {"role": "Critic", "title": "P1", "task": "b"}, {"role": "Nobody", "title": "P2", "task": "c"}]})
m = Model(plan=plan); ev, bad = go(m, team=TEAM, review=True, contexts={"small": 8192, "large": 16384})
assert not bad and m.used[0] == "large" and sorted(m.used[1:4]) == ["", "small", "small"] and m.used[4:] == ["", "large"], (bad, m.used)
assert m.asked[0][2]["properties"]["tasks"]["items"]["properties"]["role"]["enum"] == ["Cook", "Critic"] and "- Cook: Use metric" in m.asked[0][0][0]["content"]
cook = next(a[0] for a in m.asked if "Your part: P0" in a[0][-1]["content"])
assert "Your role: Cook." in cook[0]["content"] and "metric" in cook[0]["content"] and "Dutch" in m.asked[-1][0][0]["content"]
assert [t.get("role") for t in next(e for e in ev if e["type"] == "plan")["tasks"]] == ["Cook", "Critic", ""]
ev, bad = go(Model(plan="junk"), team=TEAM, contexts={"small": 8192, "large": 16384}); assert not bad
m = Model(); ev, bad = go(m, in_turn=True); assert not bad and m.most == 1 and len(m.asked) == 5, "one after the other"
assert [e["id"] for e in ev if e["type"] == "start"] == ["plan", 0, 1, 2, "final"]
m = Model(bad=("P0",)); ev, bad = go(m, in_turn=True); assert not bad and len(m.asked) == 5, "one that fails does not stop the next"
# Every agent stays within the chat of its own model.
sizes = {"small": 4096, "large": 16384}
m = Model(plan=plan, answer="{} " + "long text " * 9000, slow=0); ev, bad = go(m, team=TEAM, contexts=sizes, review=True, thinks=True)
assert not bad
for (messages, most, _), model in zip(m.asked, m.used):
    assert sum(count(x["content"]) for x in messages) + most <= sizes.get(model, 16384), (model, most)
m = Model(answer="{}" + "x" * 40000); r = swarm.run("job", 3, 16384, m, count, in_turn=True)
for e in r:
    if e["type"] == "text" and e["id"] == 0:
        break
r.close(); time.sleep(0.3)
assert m.now == 0 and len(m.asked) == 2, "stopping also cancels the workers that have not started"

# Building on each other: each worker sees what came before, in order, and nothing else changes that.
m = Model(bad=("P1",)); ev, bad = go(m, build=True); told = [a[0][-1]["content"] for a in m.asked]
assert not bad and m.most == 1 and "Result of" not in told[1] and "Result of P0" in told[2] and "Result of P0" in told[3] and "### Part: P1" not in told[3]
assert "one after the other" in m.asked[0][0][0]["content"] and "at the same time" not in m.asked[0][0][0]["content"]
m = Model(); go(m, in_turn=True); assert not any("Workers before you" in a[0][-1]["content"] for a in m.asked), "one at a time stays as it was"
for context in (3000, 4096, 8192, 40960):
    for thinks in (False, True):
        m = Model(parts=8, answer="{} " + "long text " * 9000, slow=0); ev, bad = go(m, workers=8, context=context, thinks=thinks, build=True, review=True)
        assert not bad, (context, thinks, bad)
        for messages, most, _ in m.asked:
            assert sum(count(x["content"]) for x in messages) + most <= context, (context, thinks, most)
        n = sum("Your part: " in a[0][-1]["content"] for a in m.asked); assert n < 2 or "Workers before you" in m.asked[n][0][-1]["content"]

# Whatever the sizes, all results and the final answer fit in the checker's chat.
for context in (4096, 8192, 40960):
    for thinks, review in ((False, False), (True, False), (False, True), (True, True)):
        for n in (1, 4, 8):
            m = Model(parts=n, answer="{} " + "long text " * 9000, slow=0)
            ev, bad = go(m, workers=n, context=context, thinks=thinks, review=review)
            assert not bad, (context, n, bad)
            for messages, most, _ in m.asked:
                used = sum(count(x["content"]) for x in messages) + most
                assert used <= context, (context, thinks, n, used)
            assert m.asked[1][1] >= swarm.LEAST

ev, bad = go(Model(parts=8), workers=8, context=2048)
assert not bad and ev[0]["type"] == "note" and len(next(e for e in ev if e["type"] == "plan")["tasks"]) < 8
assert go(Model(), context=2048, workers=8, tasks=[{"title": str(i), "task": "x"} for i in range(8)])[1], "an edited plan is not cut"

# Closing the page stops every agent.
m = Model(answer="{}" + "x" * 40000); r = swarm.run("job", 3, 16384, m, count)
for e in r:
    if e["type"] == "text" and e["id"] == 2:
        break
r.close(); time.sleep(0.3)
assert m.now == 0 and m.stopped == 3, (m.now, m.stopped)
print("all passed")
