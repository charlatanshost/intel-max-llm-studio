"""
Downloads from Hugging Face that can be paused, cancelled and continued, also after a restart.

Each file is fetched in pieces over several connections. A piece is written to the disk before it is
noted as done, in a small file next to the model. At the end every file is compared with the checksum
that Hugging Face lists for it. (The huggingface_hub library starts an interrupted file from zero.)
"""

import hashlib
import json
import os
import queue
import shutil
import threading
import time
from collections import deque
from pathlib import Path

import requests

NOTE = ".incomplete"                # a folder that has this file is a download that has not finished
PIECE = 16 * 1024 ** 2
CONNECTIONS = 6
WAITS = (1, 2, 4, 8, 15, 30)        # seconds before each new try of a piece
SPARE = 2 * 1000 ** 3               # bytes that stay free on the disk
RUNNING = ("starting", "downloading", "checking")


class Failed(Exception):
    """The message is for the user."""


class _Stopped(Exception):
    pass


def _safe(name: str) -> bool:
    parts = name.split("/")
    return bool(name) and "\\" not in name and not any(p in ("", ".", "..") for p in parts) and parts[0] != NOTE \
        and not any(ord(c) < 32 for c in name)


def look_up(repo: str, wanted=None, skip=()) -> tuple[str, list[dict]]:
    """(revision, files with size and checksum) of a repo. `wanted` are the only files to take."""
    from huggingface_hub import HfApi
    from huggingface_hub.utils import filter_repo_objects
    info = HfApi().model_info(repo, files_metadata=True)
    there = {f.rfilename: f for f in info.siblings}
    names = list(wanted) if wanted else list(filter_repo_objects(there, ignore_patterns=list(skip)))
    files = []
    for n in names:
        if n not in there or there[n].size is None:
            raise Failed(f"Hugging Face does not list {n} in {repo}")
        if not _safe(n):
            raise Failed(f"{n!r} is not a usable file name")
        f = there[n]
        files.append({"name": n, "size": f.size, **({"sha256": f.lfs.sha256} if f.lfs else {"git": f.blob_id})})
    return info.sha, files


def _address(repo: str, name: str, revision: str) -> tuple[str, dict]:
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    return hf_hub_url(repo, name, revision=revision), build_hf_headers()


class Download:
    def __init__(self, folder: Path, note: dict, finish, log=lambda kind, text: None):
        """finish(download) puts the complete files where they belong."""
        self.folder, self.note, self.finish, self.log = Path(folder), note, finish, log
        self.status, self.error, self.started = "paused", "", time.time()
        self._lock, self._stop, self._thread = threading.Lock(), threading.Event(), None
        self._flying, self._seen = 0, deque(maxlen=12)      # bytes of unfinished pieces; (time, bytes) for the speed

    key = property(lambda self: self.note["key"])

    # ---------- the note on the disk ----------
    def _save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / f"{NOTE}.tmp"
        with open(tmp, "w") as f:
            json.dump(self.note, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.folder / NOTE)

    @staticmethod
    def _length(f: dict, piece: int) -> int:
        return min(PIECE, f["size"] - piece * PIECE)

    def have(self) -> int:
        """Bytes that a pause would keep."""
        with self._lock:
            return sum(f["size"] if f.get("done") else sum(self._length(f, p) for p in f.get("pieces", []))
                       for f in self.note.get("files", []))

    def total(self) -> int:
        return sum(f["size"] for f in self.note.get("files", [])) or self.note.get("size", 0)

    def facts(self) -> dict:
        total, have = self.total(), min(self.total(), self.have() + (self._flying if self.status == "downloading" else 0))
        out = {"repo": self.key, "status": self.status, "total": total, "downloaded": have, "started": self.started,
               "dest": str(self.folder), "can_continue": self.status in ("paused", "error")}
        if self.error:
            out["error"] = self.error
        if total:
            out["percent"] = round(100 * have / total, 1)
        if self.status == "downloading":
            now = time.time()
            if not self._seen or now - self._seen[-1][0] >= 1:
                self._seen.append((now, have))
            (t0, b0), (t1, b1) = self._seen[0], self._seen[-1]
            if t1 - t0 >= 3 and b1 > b0:
                out["speed"] = round((b1 - b0) / (t1 - t0))
                out["seconds_left"] = round((total - have) / out["speed"])
        return out

    # ---------- what the user can do ----------
    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise Failed("This download is still stopping. Try again in a moment.")
            self.status, self.error, self._stop = "starting", "", threading.Event()
            self._flying = 0
            self._seen.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def pause(self, wait: float = 20) -> bool:
        """False if it could not be stopped in time, or was already moving its files into place."""
        self._stop.set()
        t = self._thread
        if t and t is not threading.current_thread():
            t.join(wait)
        return not (t and t.is_alive()) and self.status != "done"

    def cancel(self) -> bool:
        if not self.pause():
            return False
        # Only a folder with our note in it is ever removed.
        if (self.folder / NOTE).exists() and not self.folder.is_symlink():
            shutil.rmtree(self.folder)
        self.status = "cancelled"
        return True

    # ---------- the work ----------
    def _run(self) -> None:
        try:
            if not self.note.get("files"):
                revision, files = look_up(self.note["repo"], self.note.get("wanted"), self.note.get("skip", ()))
                need = self.note.get("needs")
                if need and not any(f["name"] == need for f in files):
                    raise Failed(f"This repo has no {need}, so it cannot be loaded here")
                self.note.update(revision=revision, files=files)
                self._save()
            left = self.total() - self.have()
            if left + SPARE > (free := shutil.disk_usage(self.folder).free):
                raise Failed(f"Not enough free disk space: {left / 1e9:.1f} GB still to download and {free / 1e9:.1f} GB free")
            self.status = "downloading"
            for f in self.note["files"]:
                if not f.get("done"):
                    self._file(f)
            if self._stop.is_set():
                raise _Stopped
            self.finish(self)
            self.status = "done"
            self.log("download", f"{self.key} installed")
        except _Stopped:
            self.status = "paused"
        except Exception as exc:                                 # noqa: BLE001
            self.error = str(exc)[:300] or type(exc).__name__
            self.status = "error"
            self.log("error", f"download of {self.key} failed: {self.error}")

    def _file(self, f: dict) -> None:
        final = self.folder / f["name"]
        part = final.with_name(final.name + ".part")
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.is_file() and final.stat().st_size == f["size"] and self._matches(final, f):
            return self._done(f)            # left by an older version, or finished just before a crash
        with self._lock:
            if not part.is_file() or part.stat().st_size != f["size"]:
                f["pieces"] = []
        with open(part, "r+b" if part.is_file() else "w+b") as out:
            out.truncate(f["size"])
            self._pieces(f, out.fileno())
        self.status = "checking"
        if not self._matches(part, f):
            part.unlink()
            with self._lock:
                f["pieces"] = []
                self._save()
            raise Failed(f"{f['name']} arrived damaged and was removed. Continue to download it again.")
        os.replace(part, final)
        self._done(f)
        self.status = "downloading"

    def _done(self, f: dict) -> None:
        with self._lock:
            f["done"] = True
            f.pop("pieces", None)
            self._save()

    def _pieces(self, f: dict, out: int) -> None:
        todo, have, wrong = queue.SimpleQueue(), set(f.get("pieces", [])), []
        missing = [p for p in range(-(-f["size"] // PIECE)) if p not in have]
        for p in missing:
            todo.put(p)

        def work():
            with requests.Session() as web:
                while not self._stop.is_set() and not wrong:
                    try:
                        p = todo.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        self._piece(web, f, p, out, wrong)
                    except Exception as exc:                     # noqa: BLE001
                        wrong.append(exc)
        workers = [threading.Thread(target=work, daemon=True) for _ in range(min(CONNECTIONS, len(missing)))]
        for w in workers:
            w.start()
        for w in workers:
            w.join()                # before the file is closed
        real = [e for e in wrong if not isinstance(e, _Stopped)]
        if real:
            raise real[0]
        if self._stop.is_set():
            raise _Stopped

    def _piece(self, web, f: dict, p: int, out: int, wrong: list) -> None:
        first, size = p * PIECE, self._length(f, p)
        url, headers = _address(self.note["repo"], f["name"], self.note["revision"])
        whole = size == f["size"]           # small files may come compressed, and then not in pieces
        headers |= {"Accept-Encoding": "identity"} | ({} if whole else {"Range": f"bytes={first}-{first + size - 1}"})
        for again in range(len(WAITS) + 1):
            got, wait = 0, WAITS[min(again, len(WAITS) - 1)]
            try:
                with web.get(url, headers=headers, stream=True, timeout=(10, 30)) as r:
                    if r.status_code in (401, 403, 404, 410, 451):
                        raise Failed({404: f"Hugging Face no longer has {f['name']}"}.get(
                            r.status_code, f"Hugging Face does not allow this download (error {r.status_code}). Some models need an account "
                            "that has accepted their terms."))
                    if r.status_code == 429 and r.headers.get("Retry-After", "").isdigit():
                        wait = min(120, int(r.headers["Retry-After"]))
                    if r.status_code != (200 if whole else 206):
                        raise requests.HTTPError(f"Hugging Face answered with error {r.status_code}")
                    if not whole and not r.headers.get("Content-Range", "").startswith(f"bytes {first}-{first + size - 1}/"):
                        raise requests.HTTPError("Hugging Face sent another part of the file")
                    for data in r.iter_content(1024 ** 2):
                        if self._stop.is_set() or wrong:
                            raise _Stopped
                        if got + len(data) > size:
                            raise requests.HTTPError("Hugging Face sent more than asked for")
                        at = 0
                        while at < len(data):
                            at += os.pwrite(out, data[at:], first + got + at)
                        got += len(data)
                        with self._lock:
                            self._flying += len(data)
                if got != size:
                    raise requests.ConnectionError("the connection ended early")
                os.fdatasync(out)
                with self._lock:
                    f.setdefault("pieces", []).append(p)
                    self._flying -= got
                    got = 0
                    self._save()
                return
            except requests.RequestException as exc:
                if again == len(WAITS):
                    raise Failed(f"The connection to Hugging Face failed: {str(exc)[:200]}") from None
                if self._wait(wait, wrong):
                    raise _Stopped from None
            finally:
                if got:
                    with self._lock:
                        self._flying -= got

    def _wait(self, seconds: float, wrong: list) -> bool:
        until = time.time() + seconds
        while time.time() < until:
            if self._stop.wait(0.2) or wrong:
                return True
        return False

    def _matches(self, path: Path, f: dict) -> bool:
        h = hashlib.sha256() if "sha256" in f else hashlib.sha1(f"blob {f['size']}\0".encode())
        with open(path, "rb") as file:
            while data := file.read(8 * 1024 ** 2):
                if self._stop.is_set():
                    raise _Stopped
                h.update(data)
        return h.hexdigest() == f.get("sha256", f.get("git"))


class Downloads:
    """All downloads that the page shows, the newest last. One runs at a time."""

    def __init__(self, log):
        self.all: dict[str, Download] = {}
        self.log, self.lock = log, threading.Lock()

    def running(self) -> str:
        return next((k for k, d in self.all.items() if d.status in RUNNING), "")

    def add(self, folder: Path, note: dict, finish) -> Download:
        """Start it. What an earlier try of the same files left in the folder is used."""
        with self.lock:
            if busy := self.running():
                raise Failed(f"{busy} is downloading. Pause it first, or wait.")
            before = _read_note(folder)
            if before and before["key"] == note["key"]:
                note = before
            old = self.all.pop(note["key"], None)
            if old and not old.pause():
                raise Failed("This download is still stopping. Try again in a moment.")
            d = self.all[note["key"]] = Download(folder, note, finish, self.log)
            d._save()
            d.start()
            return d

    def find(self, folder: Path, finish) -> None:
        """Downloads that a restart interrupted: they wait until the user continues them."""
        for n in sorted(folder.glob(f"*/{NOTE}")) if folder.is_dir() else []:
            if not n.parent.is_symlink() and (note := _read_note(n.parent)) and note["key"] not in self.all:
                self.all[note["key"]] = Download(n.parent, note, finish, self.log)

    def act(self, key: str, what: str) -> None:
        d = self.all.get(key)
        if not d or what not in ("pause", "continue", "cancel"):
            raise Failed("There is no such download")
        if what == "continue":
            with self.lock:
                if busy := self.running():
                    raise Failed(f"{busy} is downloading. Pause it first, or wait.")
                if d.status not in ("paused", "error"):
                    raise Failed("This download cannot be continued")
                d.start()
        elif d.status == "done":
            raise Failed("This download has already finished")
        elif what == "pause":
            if not d.pause():
                raise Failed("It is just finishing" if d.status == "done" else "It is still stopping. Look again in a moment.")
        else:
            if not d.cancel():
                raise Failed("It has just finished" if d.status == "done" else "It is still stopping. Try again in a moment.")
            self.all.pop(key, None)
        self.log("download", f"{dict(pause='paused', cancel='cancelled')[what] if what != 'continue' else 'continuing'} {key}")


def _read_note(folder: Path) -> dict | None:
    """The note, if it is one of ours and names nothing outside the folder."""
    try:
        note = json.loads((folder / NOTE).read_text())
        good = isinstance(note["key"], str) and isinstance(note["repo"], str) and all(
            _safe(f["name"]) and f["size"] >= 0 and ("sha256" in f or "git" in f) for f in note.get("files", []))
        return note if good and (not note.get("files") or note.get("revision")) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None
