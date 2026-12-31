"""Turns text into numbers that are close together when the meaning is. documents.py finds passages with it.

A small model does this, EmbeddingGemma 2 (Apache 2.0, 310 MB), in a llama-server of its own on the card. It starts when it is needed
and stops when nobody has used it for a while and no other model is loaded, so that the card can rest. It is optional: without it, and whenever it fails,
passages are found by their words alone.

Download it with: xpu-env/bin/python server/meaning.py"""
import hashlib
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

import gguf_engine

REPO, REVISION = "ggml-org/embeddinggemma-2-GGUF", "6ea3e3a309d12a4779cfda98b8c19800d2d5da71"
FILE, SIZE = "embeddinggemma-2-Q8_0.gguf", 309855456
SHA256 = "2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135"
MODEL = gguf_engine.GGUF_DIR / "meaning" / FILE
NAME = "embeddinggemma2_256"    # goes with the saved numbers. Numbers of different models cannot be compared
LENGTH = 256                    # of the 768 numbers. The model is trained so that the first ones say the most
AT_ONCE, TOKENS = 16, 2048      # texts in one pass, and the longest text
IDLE = 300                      # seconds until it stops


class Unavailable(Exception):
    """The message is for the log and the page."""


def installed() -> bool:
    return MODEL.is_file()


class Helper:
    def __init__(self, log_path: Path, log=lambda kind, text: None, keep=lambda: False, blocked=lambda: False):
        """blocked() says whether the card is needed for something else now. keep() says whether it should go on running although nobody uses it. Starting takes some seconds."""
        self.log_path, self.log, self.keep, self.blocked = log_path, log, keep, blocked
        self._lock, self._proc, self._port, self._used, self._failed = threading.RLock(), None, 0, 0.0, 0.0

    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _get(self, method: str, path: str, body=None, timeout: float = 120) -> dict:
        conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=timeout)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
            r = conn.getresponse()
            data = r.read()
        finally:
            conn.close()
        if r.status != 200:
            raise Unavailable(gguf_engine._message(data))
        return json.loads(data)

    def _start(self) -> None:
        if not installed():
            raise Unavailable("the model for searching by meaning is not installed")
        if self.blocked():
            raise Unavailable("the card is being tested")
        if time.time() - self._failed < 60:
            raise Unavailable("the model for searching by meaning did not start")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self._port = s.getsockname()[1]
        env = {**os.environ, "ZES_ENABLE_SYSMAN": "1", "GGML_SYCL_DYNAMIC_PRECISION": "BF16"}
        env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu")
        # A text is read in one pass, so a pass must hold the longest one.
        args = ["-m", str(MODEL), "--host", "127.0.0.1", "--port", str(self._port), "--embedding", "-ngl", "999", "-fit", "off",
                "-np", str(AT_ONCE), "-c", str(AT_ONCE * TOKENS), "-b", str(TOKENS), "-ub", str(TOKENS)]
        t0 = time.time()
        with open(self.log_path, "w") as out:
            self._proc = subprocess.Popen(["bash", "-c", f'source {gguf_engine.SETVARS} >/dev/null 2>&1; exec "$0" "$@"', str(gguf_engine.SYCL_BIN), *args],
                                          env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            while True:
                if not self.running():
                    raise Unavailable("the model for searching by meaning stopped while it started")
                try:
                    self._get("GET", "/health", timeout=5)
                    break
                except (OSError, Unavailable, http.client.HTTPException):
                    if time.time() - t0 > 180:
                        raise Unavailable("the model for searching by meaning did not start in time") from None
                    time.sleep(0.1)
        except BaseException:
            self._failed = time.time()
            self.stop()
            raise
        self.log("documents", f"started the model for searching by meaning in {time.time() - t0:.1f}s")
        threading.Thread(target=self._rest, args=(self._proc,), daemon=True).start()

    def _rest(self, proc) -> None:
        while proc.poll() is None:
            time.sleep(5)
            with self._lock:
                if self._proc is proc and time.time() - self._used > IDLE and not self.keep():
                    self.stop()

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def _vectors(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            self._used = time.time()
            if not self.running():
                self._start()
            try:
                found = self._get("POST", "/v1/embeddings", {"input": texts})["data"]
            except (OSError, http.client.HTTPException) as exc:
                self.stop()
                raise Unavailable(f"the model for searching by meaning did not answer: {exc}") from exc
            self._used = time.time()
        v = np.array([d["embedding"][:LENGTH] for d in sorted(found, key=lambda d: d["index"])], np.float32)
        size = np.linalg.norm(v, axis=1, keepdims=True)
        if v.shape != (len(texts), LENGTH) or not np.isfinite(v).all() or not size.all():
            raise Unavailable("the model for searching by meaning gave unusable numbers")
        return v / size

    def question(self, text: str) -> np.ndarray:
        return self._vectors([f"task: search result | query: {text}"])[0]

    def passages(self, texts: list[tuple[str, str]]) -> np.ndarray:
        """[(name of the file, passage)]"""
        full = [f"title: {name} | text: {text}" for name, text in texts]
        try:
            return self._vectors(full)
        except Unavailable:
            if not self.running():
                raise
        # One of them may have more tokens than fit. Its start has to do.
        out = []
        for t in full:
            while True:
                try:
                    out.append(self._vectors([t])[0])
                    break
                except Unavailable:
                    if not self.running() or len(t) < 200:
                        raise
                    t = t[:len(t) // 2]
        return np.array(out)


def fetch(progress=lambda done: None) -> None:
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    part, digest, done = MODEL.with_suffix(".part"), hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{FILE}", timeout=60) as r, open(part, "wb") as out:
            while block := r.read(1 << 20):
                digest.update(block)
                out.write(block)
                done += len(block)
                progress(done)
        if digest.hexdigest() != SHA256:
            raise Unavailable("the file arrived damaged, try again")
        part.replace(MODEL)
    finally:
        part.unlink(missing_ok=True)


if __name__ == "__main__":
    if installed():
        sys.exit(f"{MODEL} is already there")
    print(f"Downloading {REPO}/{FILE}, {SIZE / 1e6:.0f} MB", flush=True)
    try:
        fetch()
    except (OSError, Unavailable) as exc:
        sys.exit(f"That did not work: {exc}")
    print(f"Wrote {MODEL}")
