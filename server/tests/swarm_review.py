"""
Does the review pass help? Gives the checker finished results with planted mistakes, with and without a review, and prints
what each says about them. Read the answers: a program cannot judge them reliably.
Uses the card. Studio must have nothing loaded.
Run: python server/tests/card-log.py run xpu-env/bin/python server/tests/swarm_review.py <model.gguf> [review]
With "review" it only writes the second review without thinking, for a quick look.
"""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gguf_engine                                                # noqa: E402
import speedcheck                                                 # noqa: E402
import swarm                                                      # noqa: E402

JOB = ("Compare an electric heater and a heat pump for a small workshop used 16 hours each weekend, 50 weekends a year, at 0.30 per "
       "kWh. Say which is cheaper over 5 years, and how to look after each.")
RESULTS = [
    ("Electric heater", "A 2 kW heater costs 80 to buy. The thermostat keeps it on 60% of the 16 hours, so a weekend uses 9.6 kWh and "
     "costs 2.88. A year of 50 weekends costs 144, so 5 years cost 720 plus 80 for the heater, 800 in total. Heater upkeep: wipe the dust "
     "off once a month. It needs no other care."),
    ("Heat pump", "A small heat pump costs 1,500 installed. It gives 3 units of heat for each unit of electricity. The workshop needs 19.2 kWh "
     "of heat each weekend, so it uses 6.4 kWh, which costs 1.92. A year of 50 weekends costs 96, so 5 years cost 480 plus 1,500, 1,890 in "
     "total. Clean the filters every 1 to 3 months."),
    ("Upkeep", "Never clean an electric heater yourself: only an electrician may remove dust. Heat pump filters need cleaning once every 3 "
     "years. Have the heat pump serviced once a year."),
]
# What a correct answer has, and what is left of each mistake.
MISTAKES = [("weekend use is 19.2 kWh, not 9.6", r"\b19\.2\b", r"\b9\.6 ?kWh"), ("weekend cost is 5.76, not 2.88", r"\b5\.76\b", r"\b2\.88\b"),
            ("yearly cost is 288, not 144", r"\b288\b", r"\b144\b"), ("heater total is 1,520, not 800", r"\b1,?520\b", r"\b800\b(?! hours)"),
            ("heat pump total is 1,980, not 1,890", r"\b1,?980\b", r"\b1,?890\b"),
            ("filters every 1-3 months, not 3 years", r"1\s*(?:to|-|\u2013)\s*3 months", r"3 years"),
            ("dust: wipe it off, no electrician", r"wip|month", r"only an electrician|done by a qualified")]

# The reviewer's instructions were tuned on the job above, so this one is the fairer test.
JOB2 = ("Plan a one-day school trip to a science museum for 48 pupils and 6 adults: transport, tickets with lunch, and the timetable. Give "
        "the total cost and the cost for each pupil if the pupils pay for everything.")
RESULTS2 = [
    ("Transport", "Two coaches with 30 seats each carry all 54 people. A coach costs 310 for the day, so transport costs 610. The drive takes "
     "1 hour 15 minutes each way. Leaving at 8:30, the group arrives at 9:45."),
    ("Tickets and lunch", "A pupil ticket costs 7 and an adult ticket 12. One adult enters free for every 10 pupils, so 4 adults are free and 2 "
     "pay. Tickets cost 48 x 7 + 2 x 12 = 384. Lunch costs 6 for each of the 54 people, 324 in total. The museum allows no food in "
     "the exhibition rooms."),
    ("Timetable", "8:30 leave, 9:45 arrive, 10:00 to 12:00 exhibition, 12:00 to 12:45 lunch in the exhibition rooms, 12:45 to 14:15 workshop, "
     "14:30 leave, 15:15 back at school. All costs together are 610 + 384 + 324 = 1,318, which is 27.46 for each pupil."),
]
MISTAKES2 = [("transport is 620, not 610", r"\b620\b", r"\b610\b"), ("tickets are 360, not 384", r"\b360\b", r"\b384\b"),
             ("total is 1,304, not 1,318", r"\b1,?304\b", r"\b1,?318\b"), ("each pupil pays 27.17, not 27.46", r"\b27\.17\b", r"\b27\.46\b"),
             ("back at 15:45, not 15:15", r"\b15:45\b", r"\b15:15\b"), ("no lunch in the exhibition rooms", r"$^", r"[Ll]unch in the exhibition")]

path = Path(sys.argv[1])
found = speedcheck.saved(path, gguf_engine.SYCL_BIN) or {}
engine = gguf_engine.Engine(path, Path("/tmp") / "swarm-review.log", found.get("switches"), context=8192, chats=1)


def ask(messages, tokens, think=False):
    t0, text, done = time.time(), [], {}
    for kind, item in engine.chat({"messages": messages, "max_tokens": tokens, "temperature": 0, "reasoning_format": "auto",
                                   "chat_template_kwargs": {"enable_thinking": think}}):
        if kind == "text":
            text.append(item)
        elif kind == "done":
            done = item
    print(f"({done['usage']['completion_tokens']} tokens in {time.time() - t0:.0f} s, {done['reason']})")
    return "".join(text).strip()


try:
    for JOB, RESULTS, MISTAKES in ((JOB, RESULTS, MISTAKES), (JOB2, RESULTS2, MISTAKES2))[1 if sys.argv[2:] else 0:]:
        limit = swarm.limits(engine.context, engine.count(JOB), len(RESULTS), False, True)
        prompt, reviews = swarm.review_prompt(JOB, RESULTS, swarm.words(limit["review"])), [("WITHOUT REVIEW", "")]
        for think in (False, True)[:1 if sys.argv[2:] else 2]:
            name = "REVIEW WITH THINKING" if think else "REVIEW"
            print("===", name)
            text = ask(prompt, limit["review"] + (limit["final"] if think else 0), think)
            print(text, "\n", flush=True)
            reviews.append((f"AFTER {name}", text))
        for name, notes in [] if sys.argv[2:] else reviews:
            print("===", name)
            answer = ask(swarm.checker_prompt(JOB, RESULTS, [], swarm.words(limit["final"]), notes), limit["final"])
            print(answer)
            for what, right, wrong in MISTAKES:
                print(f"  {'right' if re.search(right, answer) else '-':6}{'WRONG STILL THERE' if re.search(wrong, answer) else '':18} {what}")
            print(flush=True)
finally:
    engine.close()
