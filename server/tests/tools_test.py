"""Tool use and structured answers through the API, with a real model.
Run: python server/tests/tools_test.py MODEL [http://localhost:8001]"""
import json, sys, time, urllib.error, urllib.request

MODEL, BASE = sys.argv[1], (sys.argv[2:] or ["http://localhost:8001"])[0]
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["C", "F"]}},
                          "required": ["city", "unit"]}}}
ask = lambda t: {"role": "user", "content": t}
bad = 0


def call(messages, stream=False, **more):
    body = {"model": MODEL, "messages": messages, "temperature": 0, "stream": stream, **more}
    r = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=300) as f:
            if not stream:
                return json.load(f)["choices"][0]
            m, out = {"content": "", "reasoning_content": "", "tool_calls": {}}, {}
            for line in f:
                if not line.startswith(b"data: {"):
                    continue
                d = json.loads(line[6:])
                if "error" in d:
                    return d
                c = d["choices"][0]
                for k in ("content", "reasoning_content"):
                    m[k] += c["delta"].get(k) or ""
                for t in c["delta"].get("tool_calls") or []:
                    x = m["tool_calls"].setdefault(t["index"], {"id": t.get("id"), "type": "function", "function": {"name": "", "arguments": ""}})
                    for k, v in t["function"].items():
                        x["function"][k] += v or ""
                out["finish_reason"] = c["finish_reason"]
            return {**out, "message": {**m, "tool_calls": list(m["tool_calls"].values())}}
    except urllib.error.HTTPError as e:
        return {"status": e.code, **json.loads(e.read())}


def check(name, r, f):
    global bad
    try:
        ok = f(r)
    except Exception as e:
        ok = False; name += f" ({type(e).__name__}: {e})"
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"\n     {json.dumps(r)[:700]}"), flush=True)


def calls(r):
    return [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in r["message"].get("tool_calls") or []]


clean = lambda r: "<think" not in (r["message"]["content"] or "") and "<|" not in (r["message"]["content"] or "")
paris = lambda r: r["finish_reason"] == "tool_calls" and calls(r)[0][0] == "get_weather" and calls(r)[0][1]["city"].startswith("Paris") and clean(r)
q = [ask("What is the weather in Paris in Celsius?")]
schema = {"type": "json_schema", "json_schema": {"name": "p", "schema": {"type": "object", "properties": {
    "name": {"type": "string"}, "age": {"type": "integer"}, "pets": {"type": "array", "items": {"type": "string"}}},
    "required": ["name", "age", "pets"], "additionalProperties": False}}}
person = lambda r: json.loads(r["message"]["content"]) == {"name": "Ana", "age": 31, "pets": ["Rex", "Milo"]}
info = [ask("Ana is 31 and has two dogs, Rex and Milo. Extract her name, age and pets (names only).")]

first = call(q, tools=[WEATHER])
if "not made to use tools" in first.get("detail", ""):
    check("refuses tools", first, lambda r: r["status"] == 400)
else:
    check("calls a tool", first, paris)
    check("calls a tool, streamed", call(q, True, tools=[WEATHER]), paris)
    if first.get("message", {}).get("tool_calls"):
        t = first["message"]["tool_calls"][0]
        check("uses the result", call(q + [first["message"], {"role": "tool", "tool_call_id": t["id"], "content": '{"temp": 17, "sky": "rain"}'}], tools=[WEATHER]),
              lambda r: "17" in r["message"]["content"] and not calls(r) and clean(r))
    check("answers without a tool", call([ask("Say hello in French, in one word.")], tools=[WEATHER]), lambda r: "onjour" in r["message"]["content"] and not calls(r) and clean(r))
    check("made to use a tool", call([ask("I am in Oslo and like Celsius.")], tools=[WEATHER], tool_choice="required"), lambda r: calls(r)[0][1]["city"].startswith("Oslo"))
    check("two calls at once", call([ask("Compare the weather in Rome and Lima, in Celsius. Look up both now.")], tools=[WEATHER], parallel_tool_calls=True),
          lambda r: {c[1]["city"].split(",")[0] for c in calls(r)} == {"Rome", "Lima"})
check("answers in a schema", call(info, response_format=schema), person)
check("answers in a schema, streamed", call(info, True, response_format=schema), person)
check("answers in JSON", call([ask("Give the capital of Peru as a JSON object with the key capital.")], response_format={"type": "json_object"}),
      lambda r: "Lima" in json.dumps(json.loads(r["message"]["content"])))
check("message in parts", call([{"role": "user", "content": [{"type": "text", "text": "Reply with the word"}, {"type": "text", "text": "banana"}]}], max_completion_tokens=2000),
      lambda r: "banana" in r["message"]["content"].lower())
check("refuses a picture", call([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]), lambda r: r["status"] == 400 and "image_url" in r["error"]["message"])
check("refuses a bad schema", call(info, response_format={"type": "json_schema", "json_schema": {"schema": {"type": "nonsense"}}}), lambda r: r["status"] == 400 and r["error"]["message"])
print("all passed" if not bad else f"{bad} failed"); sys.exit(bool(bad))
