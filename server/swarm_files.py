"""
The files that swarm workers may use: one folder, and nothing outside it.

Workers list, search and read by themselves. A change is only prepared here; it is written after the
user has approved it, and only if the file is still the one the user saw. Nothing is ever run or deleted.

Every path is opened one folder at a time without following links, so neither "..", an absolute path
nor a link inside the folder leads out of it. Hidden files (.git, .env) are left out altogether.
"""

import ast
import difflib
import operator
import os
import re
import secrets
import stat
import threading
import time
import warnings
from pathlib import Path

import attachments

BASE = Path(os.environ.get("SWARM_FILES") or Path(__file__).resolve().parent.parent / "swarm-files")
HISTORY = ".history"                # earlier versions of changed files
LARGEST_WRITE = 400_000             # characters
MOST_FILES = 2000
HIDDEN = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\xad\u061c\u180e\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff\ufff9-\ufffb]")
NAME = re.compile(r"[^\W_][\w .()+-]{0,79}")


class Refused(Exception):
    """The message goes to the model, so that it can try something else."""


def _tool(name: str, what: str, needed: list[str], **args) -> dict:
    return {"type": "function", "function": {"name": name, "description": what, "parameters": {
        "type": "object", "required": needed, "properties": args}}}


_path = {"type": "string", "description": "Path inside the folder, for example notes/plan.md"}
TOOLS = [
    _tool("calculate", "Work out a sum exactly. Use it for every calculation instead of doing it in your head.", ["expression"],
          expression={"type": "string", "description": "Numbers with + - * / // % ** and brackets, also sum(1, 2), min, max, round. For example 3*20 + 150"}),
    _tool("list_files", "List all files in the folder with their sizes.", []),
    _tool("search_files", "Find a text in all text files. Gives file, line number and line.", ["text"],
          text={"type": "string", "description": "The exact text to find. Upper and lower case do not matter."}),
    _tool("read_file", "Read a text, code, PDF or Word file. A long file comes in pieces: ask for the next with first_line.", ["path"],
          path=_path, first_line={"type": "integer", "description": "Line to start at, from 1"}),
    _tool("write_file", "Create a file, or replace all of its text. The user has to approve it first.", ["path", "content"],
          path=_path, content={"type": "string", "description": "The complete text of the file"}),
    _tool("edit_file", "Replace one passage in a text file. The user has to approve it first.", ["path", "old_text", "new_text"],
          path=_path, old_text={"type": "string", "description": "The exact text to replace. It must occur only once in the file."},
          new_text={"type": "string", "description": "What to put there instead"}),
]


_DO = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_CALL = {"sum": lambda *a: sum(a), "min": lambda *a: min(a), "max": lambda *a: max(a), "abs": abs, "round": round}


def calculate(expression) -> str:
    """Arithmetic only: the text is taken apart and never run as a program."""
    text = str(expression or "").strip().replace("\u00d7", "*").replace("\u00f7", "/").replace("\u2212", "-")
    if not text or len(text) > 2000:
        raise Refused("Give one expression, for example 3*20 + 150")

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            out = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in _DO:
            a, b = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow) and (abs(b) > 200 or abs(a) > 1e6):
                raise Refused("That power is too large")
            out = _DO[type(node.op)](a, b)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _DO:
            out = _DO[type(node.op)](value(node.operand))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CALL and not node.keywords:
            args = [x for a in node.args for x in (a.elts if isinstance(a, (ast.List, ast.Tuple)) else [a])]
            out = _CALL[node.func.id](*map(value, args))
        else:
            raise Refused("Only numbers, + - * / // % **, brackets, sum, min, max, abs and round can be used. Write numbers without "
                          "units or thousands commas")
        if type(out) not in (int, float) or abs(out) > 1e300:
            raise Refused("The result is not a usable number")
        return out
    try:
        out = value(ast.parse(text, mode="eval").body)
    except ZeroDivisionError:
        raise Refused("Division by zero") from None
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError, MemoryError):
        raise Refused(f"{text[:100]!r} is not a sum that can be worked out") from None
    # 0.1 + 0.2 is meant to be 0.3
    return f"{text} = {out if isinstance(out, int) else format(out, '.12g')}"


def broken(path: str, text: str) -> str:
    """Why this Python file cannot run at all, or nothing. It is only read, never run."""
    if not path.lower().endswith(".py"):
        return ""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(text)
    except SyntaxError as exc:
        line = (text.split("\n")[exc.lineno - 1:exc.lineno] or [""])[0] if exc.lineno else ""
        return f"line {exc.lineno}: {HIDDEN.sub('?', f'{exc.msg}: {line.strip()[:200]}')}"
    except (ValueError, RecursionError, MemoryError):
        pass
    return ""


def lines_like(old: str, new: str) -> str:
    """The new text with the line ends of the old one. Models only write plain ones."""
    return new.replace("\r\n", "\n").replace("\n", "\r\n") if "\r\n" in old else new


def folders() -> list[str]:
    try:
        return sorted(d.name for d in BASE.iterdir() if NAME.fullmatch(d.name) and d.is_dir() and not d.is_symlink())
    except OSError:
        return []


def create(name: str) -> str:
    name = " ".join(name.split())
    if not NAME.fullmatch(name) or name.endswith("."):
        raise Refused("Use letters, digits, spaces and - _ . ( ) + in the name, starting with a letter or digit")
    BASE.mkdir(exist_ok=True)
    (BASE / name).mkdir(exist_ok=True)
    for d in (BASE, BASE / name):
        try:
            d.chmod(0o2770)         # the other profiles in the group can put files there
        except PermissionError:
            pass                    # made by somebody else
    return name


class Folder:
    def __init__(self, name: str):
        if name not in folders():
            raise Refused(f"There is no folder {name!r}")
        self.name, self.root = name, BASE / name
        self._writing = threading.Lock()

    # ---------- paths ----------
    @staticmethod
    def _parts(path) -> list[str]:
        path = str(path or "").strip()
        if path.startswith("./"):
            path = path[2:]
        parts = path.split("/")
        if not path or path.startswith("/") or "\\" in path or any(ord(c) < 32 for c in path) or len(path) > 400 \
                or any(not p.strip() or p == ".." for p in parts):
            raise Refused(f"{path[:100]!r} is not a path inside the folder")
        if HIDDEN.search(path):
            raise Refused("The path has hidden characters")
        if any(p.startswith(".") for p in parts):
            raise Refused("Hidden files cannot be used")
        return parts

    def _dir(self, parts: list[str], make: bool = False) -> int:
        """An open handle on this folder, reached without following any link."""
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(self.root, flags)
        try:
            for p in parts:
                if make:
                    try:
                        os.mkdir(p, 0o770, dir_fd=fd)
                    except FileExistsError:
                        pass
                deeper = os.open(p, flags, dir_fd=fd)
                os.close(fd)
                fd = deeper
            return fd
        except BaseException:
            os.close(fd)
            raise

    def _bytes(self, parts: list[str]) -> bytes | None:
        """The file, or None if there is none."""
        name = "/".join(parts)
        try:
            d = self._dir(parts[:-1])
        except FileNotFoundError:
            return None
        except OSError:
            raise Refused(f"{name} is not inside a normal folder") from None
        try:
            # Without waiting: a pipe would block for ever.
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=d)
        except FileNotFoundError:
            return None
        except OSError:
            raise Refused(f"{name} is a link or cannot be opened") from None
        finally:
            os.close(d)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise Refused(f"{name} is not a file")
            if info.st_nlink > 1:
                raise Refused(f"{name} is shared with another place on the disk")   # a hard link
            if info.st_size > attachments.LARGEST:
                raise Refused(f"{name} is too large")
            with os.fdopen(fd, "rb", closefd=False) as f:
                return f.read(attachments.LARGEST + 1)
        finally:
            os.close(fd)

    def _text(self, path) -> tuple[str, str]:
        """(tidy path, text) of a file, also of PDF and Word files."""
        parts = self._parts(path)
        data = self._bytes(parts)
        if data is None:
            raise Refused(f"There is no file {'/'.join(parts)}. Use list_files to see what there is.")
        if not data.strip():
            return "/".join(parts), ""
        try:
            return "/".join(parts), attachments.text_of(parts[-1], data)
        except attachments.Unreadable as exc:
            raise Refused(str(exc)) from None

    # ---------- reading ----------
    def files(self) -> list[tuple[str, int]]:
        found = []
        for top, dirs, names, fd in os.fwalk(self.root, follow_symlinks=False):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for n in sorted(names):
                info = os.stat(n, dir_fd=fd, follow_symlinks=False)
                if not n.startswith(".") and stat.S_ISREG(info.st_mode):
                    found.append((os.path.relpath(os.path.join(top, n), self.root), info.st_size))
                    if len(found) >= MOST_FILES:
                        return found
        return found

    def listing(self, most: int = 200) -> str:
        found = self.files()
        lines = [f"{p} ({size:,} bytes)" for p, size in found[:most]]
        if len(found) > most:
            lines.append(f"... and {len(found) - most} more. Use search_files to find a text in them.")
        return "\n".join(lines) or "The folder is empty."

    def search(self, text: str) -> str:
        text = str(text or "").strip().lower()
        if not text:
            raise Refused("Give a text to find")
        hits, until = [], time.time() + 10
        for path, size in self.files():
            if size > 2_000_000 or time.time() > until:
                continue
            try:
                body = self._text(path)[1] if not path.lower().endswith((".pdf", ".docx")) else ""
            except (Refused, OSError):
                continue
            for i, line in enumerate(body.split("\n"), 1):
                if text in line.lower():
                    hits.append(f"{path}:{i}: {line.strip()[:200]}")
                    if len(hits) >= 60:
                        return "\n".join(hits) + "\n(There are more. Search for something more exact.)"
        return "\n".join(hits) or "Not found."

    def read(self, path, first: int, most: int) -> str:
        """Up to `most` characters, from line `first` on."""
        path, text = self._text(path)
        lines = text.split("\n")
        first = max(1, first)
        if first > len(lines):
            raise Refused(f"{path} has only {len(lines)} lines")
        out, used, i = [], 0, first - 1
        while i < len(lines) and used + len(lines[i]) + 1 <= most:
            out.append(lines[i])
            used += len(lines[i]) + 1
            i += 1
        if not out:
            out, i = [lines[i][:most] + " (line cut off)"], i + 1
        end = f"\n(Lines {first} to {i} of {len(lines)}. Go on with first_line {i + 1}.)" if i < len(lines) else ""
        return "\n".join(out) + end

    # ---------- changing ----------
    def prepare(self, tool: str, args: dict) -> dict:
        """What a change would do. Nothing is written."""
        parts = self._parts(args.get("path"))
        path, before = "/".join(parts), self._bytes(parts)
        if before is not None and parts[-1].lower().endswith((".pdf", ".docx")) or before and b"\x00" in before:
            raise Refused(f"{path} is not a text file, so it can only be read")
        try:
            old = (before or b"").decode("utf-8")
        except UnicodeDecodeError:
            raise Refused(f"{path} is not in UTF-8, so changing it could damage it") from None
        if tool == "edit_file":
            if before is None:
                raise Refused(f"There is no file {path}. Create it with write_file.")
            find, put = lines_like(old, str(args.get("old_text") or "")), lines_like(old, str(args.get("new_text") or ""))
            times = old.count(find) if find else 0
            if times != 1:
                raise Refused(f"old_text occurs {times} times in {path}. Read the file and give the exact text of one place.")
            new = old.replace(find, put)
        else:
            if not isinstance(args.get("content"), str):
                raise Refused("content is missing")
            new = args["content"]
            if new and not new.endswith("\n"):
                new += "\n"
            new = lines_like(old, new)
        if len(new) > LARGEST_WRITE:
            raise Refused(f"The text is longer than {LARGEST_WRITE:,} characters")
        if "\x00" in new:
            raise Refused("Only text can be written")
        if before is not None and new == old:
            raise Refused(f"{path} already has exactly this text")
        wrong = broken(path, new)
        if wrong and (before is None or not broken(path, old)):
            raise Refused(f"{path} was NOT changed, because it would not run any more. {wrong}. Correct this and try again. "
                          "If quotes or brackets get lost, replace whole lines or write the whole file.")
        diff = "\n".join(line.rstrip("\r\n") for line in difflib.unified_diff(
            old.splitlines(True), new.splitlines(True), "before", "after", n=3)) if before is not None else ""
        # Characters that hide or reorder text would show the user something else than what is written.
        shown = HIDDEN.sub(lambda m: f"<U+{ord(m.group()):04X}>", (diff or new).replace("\r\n", "\n"))
        try:
            after = new.encode("utf-8")
        except UnicodeEncodeError:
            raise Refused("The text has characters that cannot be written") from None
        return {"path": path, "parts": parts, "before": before, "after": after, "new": before is None, "diff": shown,
                "broken": wrong}

    def apply(self, change: dict) -> None:
        """Write an approved change, unless the file is no longer the one it was made for."""
        parts, path = change["parts"], change["path"]
        with self._writing:
            if self._bytes(parts) != change["before"]:
                raise Refused(f"{path} was changed by somebody else meanwhile. Read it again and make a new change.")
            if change["before"] is not None:
                self._keep(path, change["before"])
            try:
                d = self._dir(parts[:-1], make=True)
            except OSError:
                raise Refused(f"{path} is not inside a normal folder") from None
            tmp = f".{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o660, dir_fd=d)
                with os.fdopen(fd, "wb") as f:
                    f.write(change["after"])
                os.replace(tmp, parts[-1], src_dir_fd=d, dst_dir_fd=d)
            except OSError as exc:
                try:
                    os.unlink(tmp, dir_fd=d)
                except OSError:
                    pass
                raise Refused(f"{path} could not be written: {exc.strerror}") from None
            finally:
                os.close(d)

    def _keep(self, path: str, data: bytes) -> None:
        there = BASE / HISTORY / self.name
        there.mkdir(parents=True, exist_ok=True)
        (there / f"{time.strftime('%Y-%m-%d %H.%M.%S')} {secrets.token_hex(2)} {path.replace('/', '_')[-150:]}").write_bytes(data)


class Approvals:
    """Changes that wait for the user. The key of a change is only known to the page that runs the swarm."""

    def __init__(self):
        self._waiting, self._lock = {}, threading.Lock()

    def new(self) -> str:
        key = secrets.token_urlsafe(24)
        with self._lock:
            self._waiting[key] = [threading.Event(), None]
        return key

    def wait(self, key: str, stop: threading.Event) -> tuple[bool, str] | None:
        """(approved, what the user said), or None if the swarm was stopped."""
        ready = self._waiting[key][0]
        try:
            while not ready.wait(0.2):
                if stop.is_set():
                    return None
            return None if stop.is_set() else self._waiting[key][1]
        finally:
            with self._lock:
                self._waiting.pop(key, None)

    def peek(self, key: str, seconds: float) -> tuple[bool, str] | None:
        """The answer if it comes within this time. Call drop when done."""
        entry = self._waiting[key]
        return entry[1] if entry[0].wait(seconds) else None

    def drop(self, key: str) -> None:
        with self._lock:
            self._waiting.pop(key, None)

    def answer(self, key: str, approved: bool, note: str = "") -> bool:
        with self._lock:
            entry = self._waiting.get(key)
            if not entry or entry[0].is_set():
                return False
            entry[1] = (approved is True, note.strip()[:1000])
            entry[0].set()
            return True
