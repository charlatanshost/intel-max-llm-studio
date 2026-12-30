"""
Several agents on one job: a planner splits the job, workers answer their parts side by side or one
after the other, a reviewer lists mistakes if wanted, and a checker reads everything
and writes the final answer.

run() yields events for the page. It knows nothing about the server: it is given a function
that asks a model and one that counts tokens.

A team gives the agents roles. Each role has its own instructions and may use its own model.
"""

import json
import queue
import threading
import time
from contextlib import closing

MOST = 8                    # workers
SPARE = 700                 # tokens for the instructions around the job and the results
LEAST = 200                 # an answer shorter than this is of no use


class Problem(RuntimeError):
    """The message is shown to the user."""


class Stopped(Exception):
    pass


FIXED = ("planner", "worker", "reviewer", "checker")     # "worker" does the parts that have no role


def clean_team(team: dict | None) -> dict:
    """{"name", "roles": [{"name", "instructions", "model"}], and one such role for each of FIXED}"""
    team = team if isinstance(team, dict) else {}

    def role(found, name):
        found = found if isinstance(found, dict) else {}
        return {"name": name, "instructions": str(found.get("instructions") or "").strip()[:4000],
                "model": str(found.get("model") or "").strip()}

    roles, listed = {}, team.get("roles")
    for r in listed if isinstance(listed, list) else []:
        if isinstance(r, dict) and (name := " ".join(str(r.get("name") or "").split())[:60]):
            roles.setdefault(name, role(r, name))
    fixed = {k: role(team.get(k), k) for k in FIXED}
    if roles:
        fixed["worker"]["model"] = next(iter(roles.values()))["model"]       # so that no part needs one more model
    return {"name": " ".join(str(team.get("name") or "").split())[:60], "roles": list(roles.values())[:MOST],
            **fixed}


def models_of(team: dict, main: str, workers: int, review: bool) -> dict[str, int]:
    """The models this team uses, and how many of its agents may ask each at the same time."""
    out = {}
    for r in [team["planner"], team["checker"], *([team["reviewer"]] if review else [])]:
        out.setdefault(r["model"] or main, 1)
    for r in [*team["roles"], team["worker"]]:
        out[r["model"] or main] = workers
    return out


NOBODY = {"name": "", "instructions": "", "model": ""}


def also(role: dict) -> str:
    return f"\n\nFollow these instructions too:\n{role['instructions']}" if role["instructions"] else ""


def plan_schema(workers: int, roles: list[dict] = ()) -> dict:
    part = {"type": "object", "additionalProperties": False, "required": ["title", "task"],
            "properties": {"title": {"type": "string"}, "task": {"type": "string"}}}
    if roles:
        part["required"] = ["role", "title", "task"]
        part["properties"] = {"role": {"type": "string", "enum": [r["name"] for r in roles]}, **part["properties"]}
    return {"type": "object", "additionalProperties": False, "required": ["tasks"],
            "properties": {"tasks": {"type": "array", "items": part, "minItems": 1, "maxItems": workers}}}


def words(tokens: int) -> int:
    """A length in words that stays within this many tokens, also in tables and lists."""
    return max(50, tokens // 2 // 50 * 50)


def planner_prompt(job: str, workers: int, team: dict) -> list[dict]:
    who = "\n".join(f"- {r['name']}: {' '.join(r['instructions'].split())[:300]}" for r in team["roles"])
    if who:
        who = ("\n\nEach worker has one of these roles. Give every part to the role that suits it best. A role may get "
               f"several parts, or none if it has nothing useful to add:\n{who}")
    return [{"role": "system", "content":
             f"You split a job into parts for up to {workers} workers. They work at the same time and cannot see each "
             "other's work, so no part may need the result of another. Together the parts cover the whole job without "
             "doing anything twice. Use fewer parts when the job is small. For each part give a short title and "
             "instructions of a few sentences, with every detail of the job that the worker needs. Do not do the job "
             "yourself. Answer in JSON." + who + also(team["planner"])},
            {"role": "user", "content": job}]


def worker_prompt(job: str, tasks: list[dict], i: int, most: int, role: dict) -> list[dict]:
    you = f"\n\nYour role: {role['name']}." if role["name"] != "worker" else ""
    others = [t["title"] for k, t in enumerate(tasks) if k != i]
    return [{"role": "system", "content":
             "You are one of several workers on a job. Do only your own part, completely and correctly. Say so when you "
             "are not sure of something. Give the result itself, without talking about the job or the other workers. "
             f"Stay under {most} words, because longer results are cut off." + you + also(role)},
            {"role": "user", "content":
             f"The whole job:\n{job}\n\nYour part: {tasks[i]['title']}\n{tasks[i]['task']}"
             + (f"\n\nOther workers do: {'; '.join(others)}" if others else "")}]


def joined(results: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"### Part: {title}\n{text}" for title, text in results)


def review_prompt(job: str, results: list[tuple[str, str]], most: int, role: dict = NOBODY) -> list[dict]:
    return [{"role": "system", "content":
             "Several workers each did a part of a job. You only look for mistakes in their results; somebody else writes the "
             "final answer. First redo every calculation that can be redone from the numbers given, one short line each, with "
             "the correct result and whether the text agrees. Use every factor the text gives, such as shares, rates and counts, and "
             "carry a corrected number into the sums that follow from it. Next compare the parts with each other and look for statements "
             "that contradict, also within one part. For each, say which side is right by common knowledge and why. If you cannot "
             "tell, say so instead of choosing. Then end with a list of the real mistakes: quote the wrong words, "
             "name the part, and give the correction and which conclusions change with it. Do not list matters of style or "
             "things that are merely missing. Write \"No mistakes found\" if there are none. "
             f"Stay under {most} words." + also(role)},
            {"role": "user", "content": f"The job:\n{job}\n\nThe results:\n\n{joined(results)}\n\nNow look for mistakes."}]


def checker_prompt(job: str, results: list[tuple[str, str]], missing: list[str], most: int, review: str = "",
                   role: dict = NOBODY) -> list[dict]:
    parts = joined(results)
    found = (f"\n\nA reviewer looked for mistakes in the results and wrote:\n{review}\n\nCorrect the mistakes that are real, "
             "everywhere they appear, and also every total, comparison and recommendation that depends on them. Do not "
             "mention the review.") if review else ""
    gap = f"\n\nThese parts failed, so say what is missing: {'; '.join(missing)}" if missing else ""
    return [{"role": "system", "content":
             "Several workers each did a part of a job. Check their results for mistakes, contradictions and gaps, "
             "correct them, and write the one complete answer to the job. The reader does not see the parts, so do not "
             "mention the workers or refer to the parts. "
             f"Stay under {most} words, because a longer answer is cut off." + also(role)},
            {"role": "user", "content": f"The job:\n{job}\n\nThe results:\n\n{parts}{gap}{found}\n\nNow write the final answer to the job."}]


def read_plan(text: str, workers: int, roles: list[dict] = ()) -> list[dict]:
    """The usable tasks in a planner's reply."""
    try:
        found = json.loads(text[text.index("{"):text.rindex("}") + 1])["tasks"]
        return clean_tasks(found, workers, roles)
    except (ValueError, KeyError, TypeError):
        return []


def clean_tasks(tasks, workers: int, roles: list[dict] = ()) -> list[dict]:
    out = []
    for t in tasks if isinstance(tasks, list) else []:
        if not isinstance(t, dict):
            continue
        task = str(t.get("task") or "").strip()
        title = str(t.get("title") or "").strip() or task[:60]
        if task or title:
            role = t.get("role") if t.get("role") in [r["name"] for r in roles] else ""
            out.append({"title": title[:120], "task": task or title, **({"role": role} if roles else {})})
    return out[:workers]


def limits(context: int, job_tokens: int, tasks: int, thinks: bool, review: bool = False, worker: int = 0) -> dict:
    """How long each answer may get, so that the checker can read all of them in one chat.
    `context` is the shortest chat of checker and reviewer, `worker` that of the workers."""
    worker = worker or context
    final = min(8192, context // 2) if thinks else min(4096, context // 3)
    notes = min(1536, context // 6) if review else 0        # the reviewer's list
    each = (context - job_tokens - final - notes - SPARE) // max(1, tasks)
    if each < LEAST:
        raise Problem(f"The job takes about {job_tokens:,} tokens and each chat of this model has {context:,}, which leaves "
                      f"too little for {tasks} results. Use fewer agents, a shorter job, or a longer context under Models.")
    each = min(4096, each, worker - job_tokens - SPARE)
    if each < LEAST:
        raise Problem(f"The job and the instructions take about {job_tokens:,} tokens, too many for a worker's chat of {worker:,}.")
    # Thoughts are not passed on, but they need room as well.
    work = min(worker - job_tokens - SPARE - worker // 10, max(each, worker // 2, 1024)) if thinks else each
    return {"final": final, "result": each, "work": max(LEAST, work), "review": notes}


def that_fit(context: int, job_tokens: int, workers: int, thinks: bool, review: bool = False, worker: int = 0) -> int:
    """How many parts the checker can read, at most `workers`."""
    for n in range(workers, 1, -1):
        try:
            limits(context, job_tokens, n, thinks, review, worker)
            return n
        except Problem:
            pass
    limits(context, job_tokens, 1, thinks, review, worker)
    return 1


def shorten(text: str, tokens: int, count) -> str:
    n = count(text)
    if n <= tokens:
        return text
    return text[:int(len(text) * tokens / n * 0.95)].rstrip() + "\n(The rest was too long and is left out.)"


def run(job: str, workers: int, context: int, ask, count, tasks: list[dict] | None = None,
        plan_only: bool = False, thinks: bool = False, review: bool = False, team: dict | None = None,
        contexts: dict | None = None, in_turn: bool = False):
    """
    `contexts` has the tokens in one chat of each model that a role names, `context` those of the main model.
    With in_turn the workers go one after the other.

    ask(messages, stop, max_tokens, schema, model) yields ("text", piece), ("thinking", ""), ("progress", percent)
    and at the end ("done", {"tokens", "speed", "reason"}). It ends early once stop is set.
    """
    t0, stop, events, used = time.time(), threading.Event(), queue.Queue(), []
    job, workers, team = job.strip(), max(1, min(MOST, workers)), clean_team(team)
    roles = {r["name"]: r for r in team["roles"]}

    def room(*some) -> int:
        """The shortest chat among the models of these roles."""
        return min((contexts or {}).get(r["model"], context) for r in some)

    def agent(who, role, messages, max_tokens, schema=None) -> str:
        """One agent from start to end. Its events go to the page, its answer is returned."""
        text, done = [], {}
        events.put({"type": "start", "id": who})
        with closing(ask(messages, stop, max_tokens, schema, role["model"])) as reply:
            for kind, item in reply:
                if stop.is_set():
                    raise Stopped
                if kind == "text":
                    text.append(item)
                    events.put({"type": "text", "id": who, "text": item})
                elif kind == "done":
                    done = item
                else:
                    events.put({"type": kind, "id": who, "value": item})
        if stop.is_set():
            raise Stopped
        used.append(done.get("tokens") or 0)
        answer = "".join(text).strip()
        if not answer:
            raise Problem("used up its tokens while thinking" if done.get("reason") == "length" else "gave no answer")
        events.put({"type": "done", "id": who, **done})
        return answer + ("\n(This result was cut off here.)" if done.get("reason") == "length" else "")

    def together(jobs: dict, in_turn: bool = False) -> dict:
        """Run these agents, at the same time or in turn, and pass their events on. Gives {id: answer or None}."""
        answers = {}

        def work(some):
            for who in some:
                try:
                    if not stop.is_set():
                        answers[who] = agent(who, *jobs[who])
                except Stopped:
                    pass
                except Exception as exc:                         # noqa: BLE001
                    events.put({"type": "failed", "id": who, "error": str(exc) or type(exc).__name__})
                finally:
                    events.put(None)

        for some in [list(jobs)] if in_turn else [[who] for who in jobs]:
            threading.Thread(target=work, args=(some,), daemon=True).start()
        left = len(jobs)
        while left:
            try:
                event = events.get(timeout=1)
            except queue.Empty:
                yield {"type": "waiting"}       # lets the server notice that the page has gone
                continue
            if event is None:
                left -= 1
            else:
                yield event
        return answers

    try:
        if not job:
            raise Problem("Describe the job first.")
        # Instructions of a role are text to read as well.
        told = max(count(r["instructions"]) for r in [*roles.values(), *(team[k] for k in FIXED)])
        job_tokens = count(job) + (told if told > 100 else 0)
        ends = room(team["checker"], *([team["reviewer"]] if review else []))
        parts = room(*(roles.values() or [team["worker"]]))
        if tasks:
            tasks = clean_tasks(tasks, workers, team["roles"])
        else:
            fit = that_fit(ends, job_tokens, workers, thinks, review, parts)
            if fit < workers:
                yield {"type": "note", "text": f"Each chat has only {min(ends, parts):,} tokens, so the job is split into "
                                               f"at most {fit} part{'s' if fit > 1 else ''}. A longer context under Models allows more."}
                workers = fit
            ask_plan = planner_prompt(job, workers, team)
            left = room(team["planner"]) - sum(count(m["content"]) for m in ask_plan) - 200
            if left < LEAST:
                raise Problem("The job and the roles are too long for the planner's chat. Shorten them, or choose a longer "
                              "context under Models.")
            found = yield from together({"plan": (team["planner"], ask_plan, min(4096 if thinks else 2048, left),
                                                  plan_schema(workers, team["roles"]))})
            tasks = read_plan(found.get("plan") or "", workers, team["roles"])
            if not tasks:
                yield {"type": "note", "text": "The planner made no usable plan, so one agent does the whole job."}
                tasks = [{"title": "The whole job", "task": job}]
        if not tasks:
            raise Problem("There are no parts to work on.")
        yield {"type": "plan", "tasks": tasks}
        if plan_only:
            return
        # The instructions of a part are text the worker has to read as well.
        longest = max(count(t["task"]) for t in tasks)
        parts = room(*(roles.get(t.get("role"), team["worker"]) for t in tasks))
        limit = limits(ends, job_tokens + (0 if longest < 300 else longest), len(tasks), thinks, review, parts)
        todo = {}
        for i, t in enumerate(tasks):
            role = roles.get(t.get("role"), team["worker"])
            todo[i] = (role, worker_prompt(job, tasks, i, words(limit["result"]), role), limit["work"])
        answers = yield from together(todo, in_turn)
        if not answers:
            raise Problem("None of the agents finished their part.")
        results = [(tasks[i]["title"], shorten(answers[i], limit["result"], count)) for i in sorted(answers)]
        missing = [t["title"] for i, t in enumerate(tasks) if i not in answers]
        notes = ""
        if review:
            # Its thoughts may use the room of the final answer, which does not exist yet. A failed review does not end the run.
            most = limit["review"] + (limit["final"] if thinks else 0)
            said = yield from together({"review": (team["reviewer"], review_prompt(job, results, words(limit["review"]), team["reviewer"]), most)})
            notes = shorten(said.get("review", ""), limit["review"], count)
        final = yield from together({"final": (
            team["checker"], checker_prompt(job, results, missing, words(limit["final"]), notes, team["checker"]), limit["final"])})
        if "final" not in final:
            raise Problem("The checker did not finish. The parts are still below.")
        yield {"type": "end", "seconds": round(time.time() - t0, 1), "tokens": sum(used)}
    except Problem as exc:
        yield {"type": "error", "error": str(exc)}
    finally:
        stop.set()                  # also when the page is closed
