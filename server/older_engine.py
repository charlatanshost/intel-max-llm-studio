"""
Runs models whose own code was written for transformers 4.

On the current library such code can load and then write nonsense without any error. So it runs
in a process of its own, with the older library from xpu-env/older (setup.sh installs it).
Started as a program, this file is that process: JSON lines in, JSON lines out.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import full_models

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = Path(os.environ.get("OLDER_PACKAGES", ROOT / "xpu-env" / "older"))


def needed(cfg: dict) -> bool:
    """Whether a model with its own code was made with transformers 4, or does not say."""
    return not str(cfg.get("transformers_version") or "4").startswith("5")


class OlderEngine:
    """Same interface as the other engines."""

    def __init__(self, path: Path, log_file: Path):
        if not (PACKAGES / "transformers").is_dir():
            raise full_models.CannotLoad("This model needs an older library that is not installed yet. "
                                         "Run ./setup.sh once, then load it again.")
        self.err = open(log_file, "w")                           # noqa: SIM115
        self.proc = subprocess.Popen(
            [sys.executable, __file__, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.err, text=True, env={**os.environ, "PYTHONPATH": str(PACKAGES)})
        kind, item = self._next()
        if kind != "ready":
            self.close()
            raise full_models.CannotLoad(item if kind == "error" else
                                         f"The older library stopped while loading it, see {log_file.name}.")

    def _next(self):
        line = self.proc.stdout.readline()
        return json.loads(line) if line else ("gone", None)

    def _send(self, what: dict) -> None:
        self.proc.stdin.write(json.dumps(what) + "\n")
        self.proc.stdin.flush()

    def alive(self) -> bool:
        return self.proc.poll() is None

    def chat(self, body: dict):
        self._send(body)
        finished = False
        try:
            while not finished:
                kind, item = self._next()
                finished = kind != "text"
                if kind in ("error", "gone"):
                    raise RuntimeError(item or "The older library stopped. Send the message again to restart it.")
                yield kind, item
        finally:
            if not finished and self.alive():
                self._send({"stop": True})
                while self._next()[0] == "text":        # the card is idle once this returns
                    pass

    def close(self) -> None:
        if self.alive():
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()
        self.err.close()


def _reply(tok, model, body: dict, stop: threading.Event, say, device: str) -> None:
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer
    text = tok.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True,
                                   **body.get("chat_template_kwargs", {}))
    inputs = tok(text, return_tensors="pt").to(device)
    prompt, limit = int(inputs["input_ids"].shape[1]), body["max_tokens"]
    how = {"do_sample": False}
    if body.get("temperature"):
        how = {"do_sample": True, "temperature": body["temperature"], "top_p": body["top_p"]}
        if "top_k" in body:
            how["top_k"] = body["top_k"]
    if "repeat_penalty" in body:
        how["repetition_penalty"] = body["repeat_penalty"]
    if "seed" in body:
        torch.manual_seed(body["seed"])

    class Watch(StoppingCriteria):
        tokens = 0

        def __call__(self, ids, scores, **_):
            self.tokens = int(ids.shape[1]) - prompt
            return torch.full((ids.shape[0],), stop.is_set(), dtype=torch.bool, device=ids.device)

    watch, failure = Watch(), []
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=False)
    clean = full_models.cleaner(tok)

    def work():
        try:
            with torch.no_grad():
                model.generate(**inputs, **how, max_new_tokens=limit, pad_token_id=model.config.pad_token_id,
                               streamer=streamer, stopping_criteria=StoppingCriteriaList([watch]))
        except Exception as exc:                                 # noqa: BLE001
            failure.append(full_models._line(exc))
            streamer.end()
    t0, first = time.time(), None
    if opening := full_models.opening(tok, inputs):
        say("text", opening)
    thread = threading.Thread(target=work)
    thread.start()
    for piece in streamer:
        if piece := clean(piece):
            first = first or time.time()
            say("text", piece)
    thread.join()
    if failure:
        say("error", failure[0])
        return
    n = watch.tokens
    say("done", {"usage": {"prompt_tokens": prompt, "completion_tokens": n, "total_tokens": prompt + n},
                 "timings": {"prompt_ms": 1000 * ((first or time.time()) - t0)},
                 "reason": "length" if n >= limit else "stop"})


def main() -> None:
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)                       # anything a model prints goes to the log
    device = os.environ.get("OLDER_DEVICE", "xpu")

    def say(kind, item=None):
        out.write(json.dumps([kind, item]) + "\n")
        out.flush()

    try:
        tok, model = full_models.read(Path(sys.argv[1]), own_code=True)
        model = model.to(device).eval()
        full_models.first_words(tok, model, device)
    except Exception as exc:                                     # noqa: BLE001
        say("error", str(exc) if isinstance(exc, full_models.CannotLoad) else full_models._line(exc))
        return
    say("ready")

    todo, stop = queue.Queue(), threading.Event()

    def listen():
        for line in sys.stdin:
            body = json.loads(line)
            if "stop" in body and len(body) == 1:
                stop.set()
            else:
                stop.clear()
                todo.put(body)
        os._exit(0)                     # Studio is gone
    threading.Thread(target=listen, daemon=True).start()
    while True:
        try:
            _reply(tok, model, todo.get(), stop, say, device)
        except Exception as exc:                                 # noqa: BLE001
            say("error", full_models._line(exc))


if __name__ == "__main__":
    main()
