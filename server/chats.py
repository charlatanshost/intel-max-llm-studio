"""
Chats saved on this computer, one JSON file each, readable only by the account that runs the server.

There is no login. Someone on another device who can open the page needs the code in chats/code to
see the chats, and without it that browser keeps its own. This computer itself needs no code.

Saved swarm runs work the same way, in the folder RUNS inside it.
"""

import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

FOLDER = Path(os.environ.get("CHATS_DIR") or Path(__file__).resolve().parent.parent / "chats")
RUNS = "swarm"
LARGEST = 60 * 1024 ** 2
ID = re.compile(r"[a-z0-9]{6,40}\Z")
_lock = threading.Lock()
_heads: dict[tuple, tuple] = {}     # (kind, id) -> (modified, size, what the list shows)


class Conflict(Exception):
    """The chat was changed or deleted somewhere else since it was read."""


def _path(chat: str, kind: str = "") -> Path:
    if not ID.match(chat):
        raise ValueError("bad chat id")
    return FOLDER / kind / f"{chat}.json"


def _write(path: Path, text: str) -> None:
    FOLDER.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.parent.mkdir(mode=0o700, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def code() -> str:
    path = FOLDER / "code"
    with _lock:
        try:
            if saved := path.read_text().strip():
                return saved
        except OSError:
            pass
        new = "-".join("".join(secrets.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(4)) for _ in range(3))
        _write(path, new + "\n")
        return new


def allowed(client: str, host: str, key: str) -> bool:
    if client in ("127.0.0.1", "::1") and host in ("localhost", "127.0.0.1", "::1"):
        return True
    return secrets.compare_digest(key.strip().lower().encode(), code().encode())


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def listing(kind: str = "") -> list[dict]:
    """Newest first, without the messages. A run also has what its page put in "about"."""
    out = []
    for p in (FOLDER / kind).glob("*.json"):
        try:
            st = p.stat()
            head = _heads.get((kind, p.stem))
            if not head or head[:2] != (st.st_mtime_ns, st.st_size):
                c = _read(p)
                head = _heads[kind, p.stem] = (st.st_mtime_ns, st.st_size, {
                    "id": p.stem, "title": str(c.get("title") or "Chat"), "rev": c["rev"], "updated": c["updated"],
                    **({"about": c.get("about")} if kind else {})})
            out.append(head[2])
        except (OSError, ValueError, KeyError):
            continue        # half a file, or not one of ours
    return sorted(out, key=lambda c: -c["updated"])


def _answer(text: str) -> str:
    """A reply without its thoughts, split like the page does."""
    if "</think>" in text:
        return text.split("</think>", 1)[1]
    return "" if text.lstrip().startswith("<think>") else text


def _texts(chat: dict):
    for m in chat["messages"]:
        for f in m.get("files") or []:
            yield f"{f.get('name') or ''}: {f.get('text') or ''}"
        text = str(m.get("content") or "")
        yield _answer(text) if m.get("role") == "assistant" else text


def search(text: str) -> list[dict]:
    """Chats that have every word in the title, messages or attached files, newest first, each with
    a piece of the text around the best match. studio.html does the same for chats in the browser."""
    words = [re.compile(re.escape(w), re.I) for w in dict.fromkeys(text.lower().split()[:20])]
    if not words:
        return []
    phrase = re.compile(r"\s+".join(map(re.escape, text.split()[:20])), re.I)
    out = []
    for head in listing():
        try:
            chat = _read(_path(head["id"]))
            missing, best, piece = [w for w in words if not w.search(head["title"])], 0, ""
            for t in _texts(chat):
                hits = [m for w in words if (m := w.search(t))]
                if not hits:
                    continue
                missing = [w for w in missing if not w.search(t)]
                whole = phrase.search(t)
                score = len(words) + 1 if whole else len(hits)
                if score > best:
                    at = (whole or hits[0]).start()
                    best, piece = score, ("…" if at > 30 else "") + " ".join(t[max(0, at - 30):at + 120].split())
            if not missing:
                out.append({"id": head["id"], "title": head["title"], "text": piece})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue        # deleted meanwhile, or not one of ours
    return out


def load(chat: str, kind: str = "") -> dict | None:
    try:
        return _read(_path(chat, kind))
    except FileNotFoundError:
        return None


def save(chat: str, body: dict, rev: int, kind: str = "") -> int:
    """rev is the version the change was made to, 0 for a new chat. Returns the new version."""
    path = _path(chat, kind)
    with _lock:
        old = load(chat, kind)
        if (old["rev"] if old else 0) != rev:
            raise Conflict
        _write(path, json.dumps({**body, "id": chat, "rev": rev + 1, "updated": time.time()}, ensure_ascii=False))
    return rev + 1


def delete(chat: str, kind: str = "") -> None:
    with _lock:
        _path(chat, kind).unlink(missing_ok=True)
        _heads.pop((kind, chat), None)
