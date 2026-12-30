"""
Several agents on one job, all with the same model: a planner splits the job, workers answer
their parts at the same time, a reviewer lists mistakes if wanted, and a checker reads everything
and writes the final answer.

run() yields events for the page. It knows nothing about the server: it is given a function
that asks the model and one that counts tokens.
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


def plan_schema(workers: int) -> dict:
    part = {"type": "object", "additionalProperties": False, "required": ["title", "task"],
            "properties": {"title": {"type": "string"}, "task": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False, "required": ["tasks"],
            "properties": {"tasks": {"type": "array", "items": part, "minItems": 1, "maxItems": workers}}}


def words(tokens: int) -> int:
    """A length in words that stays within this many tokens, also in tables and lists."""
    return max(50, tokens // 2 // 50 * 50)


def planner_prompt(job: str, workers: int) -> list[dict]:
    return [{"role": "system", "content":
             f"You split a job into parts for up to {workers} workers. They work at the same time and cannot see each "
             "other's work, so no part may need the result of another. Together the parts cover the whole job without "
             "doing anything twice. Use fewer parts when the job is small. For each part give a short title and "
             "instructions of a few sentences, with every detail of the job that the worker needs. Do not do the job "
             "yourself. Answer in JSON."},
            {"role": "user", "content": job}]


def worker_prompt(job: str, tasks: list[dict], i: int, most: int) -> list[dict]:
    others = [t["title"] for k, t in enumerate(tasks) if k != i]
    return [{"role": "system", "content":
             "You are one of several workers on a job. Do only your own part, completely and correctly. Say so when you "
             "are not sure of something. Give the result itself, without talking about the job or the other workers. "
             f"Stay under {most} words, because longer results are cut off."},
            {"role": "user", "content":
             f"The whole job:\n{job}\n\nYour part: {tasks[i]['title']}\n{tasks[i]['task']}"
             + (f"\n\nOther workers do: {'; '.join(others)}" if others else "")}]


def joined(results: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"### Part: {title}\n{text}" for title, text in results)


def review_prompt(job: str, results: list[tuple[str, str]], most: int) -> list[dict]:
    return [{"role": "system", "content":
             "Several workers each did a part of a job. You only look for mistakes in their results; somebody else writes the "
             "final answer. First redo every calculation that can be redone from the numbers given, one short line each, with "
             "the correct result and whether the text agrees. Use every factor the text gives, such as shares, rates and counts, and "
             "carry a corrected number into the sums that follow from it. Next compare the parts with each other and look for statements "
             "that contradict, also within one part. For each, say which side is right by common knowledge and why. If you cannot "
             "tell, say so instead of choosing. Then end with a list of the real mistakes: quote the wrong words, "
             "name the part, and give the correction and which conclusions change with it. Do not list matters of style or "
             "things that are merely missing. Write \"No mistakes found\" if there are none. "
             f"Stay under {most} words."},
            {"role": "user", "content": f"The job:\n{job}\n\nThe results:\n\n{joined(results)}\n\nNow look for mistakes."}]


def checker_prompt(job: str, results: list[tuple[str, str]], missing: list[str], most: int, review: str = "") -> list[dict]:
    parts = joined(results)
    found = (f"\n\nA reviewer looked for mistakes in the results and wrote:\n{review}\n\nCorrect the mistakes that are real, "
             "everywhere they appear, and also every total, comparison and recommendation that depends on them. Do not "
             "mention the review.") if review else ""
    gap = f"\n\nThese parts failed, so say what is missing: {'; '.join(missing)}" if missing else ""
    return [{"role": "system", "content":
             "Several workers each did a part of a job. Check their results for mistakes, contradictions and gaps, "
             "correct them, and write the one complete answer to the job. The reader does not see the parts, so do not "
             "mention the workers or refer to the parts. "
             f"Stay under {most} words, because a longer answer is cut off."},
            {"role": "user", "content": f"The job:\n{job}\n\nThe results:\n\n{parts}{gap}{found}\n\nNow write the final answer to the job."}]


def read_plan(text: str, workers: int) -> list[dict]:
    """The usable tasks in a planner's reply."""
    try:
        found = json.loads(text[text.index("{"):text.rindex("}") + 1])["tasks"]
        return clean_tasks(found, workers)
    except (ValueError, KeyError, TypeError):
        return []


def clean_tasks(tasks, workers: int) -> list[dict]:
    out = []
    for t in tasks if isinstance(tasks, list) else []:
        if not isinstance(t, dict):
            continue
        task = str(t.get("task") or "").strip()
        title = str(t.get("title") or "").strip() or task[:60]
        if task or title:
            out.append({"title": title[:120], "task": task or title})
    return out[:workers]


def limits(context: int, job_tokens: int, tasks: int, thinks: bool, review: bool = False) -> dict:
    """How long each answer may get, so that the checker can read all of them in one chat."""
    final = min(8192, context // 2) if thinks else min(4096, context // 3)
    notes = min(1536, context // 6) if review else 0        # the reviewer's list
    each = (context - job_tokens - final - notes - SPARE) // max(1, tasks)
    if each < LEAST:
        raise Problem(f"The job takes about {job_tokens:,} tokens and each chat of this model has {context:,}, which leaves "
                      f"too little for {tasks} results. Use fewer agents, a shorter job, or a longer context under Models.")
    each = min(4096, each)
    # Thoughts are not passed on, but they need room as well.
    work = min(context - job_tokens - SPARE - context // 10, max(each, context // 2, 1024)) if thinks else each
    return {"final": final, "result": each, "work": max(LEAST, work), "review": notes}


def that_fit(context: int, job_tokens: int, workers: int, thinks: bool, review: bool = False) -> int:
    """How many parts the checker can read, at most `workers`."""
    for n in range(workers, 1, -1):
        try:
            limits(context, job_tokens, n, thinks, review)
            return n
        except Problem:
            pass
    limits(context, job_tokens, 1, thinks, review)
    return 1


def shorten(text: str, tokens: int, count) -> str:
    n = count(text)
    if n <= tokens:
        return text
    return text[:int(len(text) * tokens / n * 0.95)].rstrip() + "\n(The rest was too long and is left out.)"


def run(job: str, workers: int, context: int, ask, count, tasks: list[dict] | None = None,
        plan_only: bool = False, thinks: bool = False, review: bool = False):
    """
    ask(messages, stop, max_tokens, schema) yields ("text", piece), ("thinking", ""), ("progress", percent)
    and at the end ("done", {"tokens", "speed", "reason"}). It ends early once stop is set.
    """
    t0, stop, events, used = time.time(), threading.Event(), queue.Queue(), []
    job, workers = job.strip(), max(1, min(MOST, workers))

    def agent(who, messages, max_tokens, schema=None) -> str:
        """One agent from start to end. Its events go to the page, its answer is returned."""
        text, done = [], {}
        events.put({"type": "start", "id": who})
        with closing(ask(messages, stop, max_tokens, schema)) as reply:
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

    def together(jobs: dict) -> dict:
        """Run these agents at the same time and pass their events on. Gives {id: answer or None}."""
        answers = {}

        def work(who, args):
            try:
                answers[who] = agent(who, *args)
            except Stopped:
                pass
            except Exception as exc:                             # noqa: BLE001
                events.put({"type": "failed", "id": who, "error": str(exc) or type(exc).__name__})
            finally:
                events.put(None)

        for who, args in jobs.items():
            threading.Thread(target=work, args=(who, args), daemon=True).start()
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
        job_tokens = count(job)
        if tasks:
            tasks = clean_tasks(tasks, workers)
        else:
            fit = that_fit(context, job_tokens, workers, thinks, review)
            if fit < workers:
                yield {"type": "note", "text": f"Each chat of this model has only {context:,} tokens, so the job is split into "
                                               f"at most {fit} part{'s' if fit > 1 else ''}. A longer context under Models allows more."}
                workers = fit
            room = min(4096 if thinks else 2048, context - job_tokens - SPARE)
            found = yield from together({"plan": (planner_prompt(job, workers), room, plan_schema(workers))})
            tasks = read_plan(found.get("plan") or "", workers)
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
        limit = limits(context, job_tokens + (0 if longest < 300 else longest), len(tasks), thinks, review)
        answers = yield from together({i: (worker_prompt(job, tasks, i, words(limit["result"])), limit["work"]) for i in range(len(tasks))})
        if not answers:
            raise Problem("None of the agents finished their part.")
        results = [(tasks[i]["title"], shorten(answers[i], limit["result"], count)) for i in sorted(answers)]
        missing = [t["title"] for i, t in enumerate(tasks) if i not in answers]
        notes = ""
        if review:
            # Its thoughts may use the room of the final answer, which does not exist yet. A failed review does not end the run.
            room = limit["review"] + (limit["final"] if thinks else 0)
            said = yield from together({"review": (review_prompt(job, results, words(limit["review"])), room)})
            notes = shorten(said.get("review", ""), limit["review"], count)
        final = yield from together({"final": (checker_prompt(job, results, missing, words(limit["final"]), notes), limit["final"])})
        if "final" not in final:
            raise Problem("The checker did not finish. The parts are still below.")
        yield {"type": "end", "seconds": round(time.time() - t0, 1), "tokens": sum(used)}
    except Problem as exc:
        yield {"type": "error", "error": str(exc)}
    finally:
        stop.set()                  # also when the page is closed
