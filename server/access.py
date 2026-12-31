"""
An optional password. It can be turned off and on again without losing it.

While it is on, each request needs a login (a cookie) or the password as API key. This computer
itself is only asked if the owner chose that too ("here"), for example because several people have
an account on it. The password is stored as a scrypt hash, and logins as
hashes too, in the chats folder that only the server's account can read.

This does not encrypt the connection. For the internet, put it behind a VPN or an HTTPS proxy.
If it is forgotten, the server's account can set a new one: python server/access.py, or remove it
with python server/access.py remove
"""

import hashlib
import ipaddress
import json
import os
import secrets
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import chats

SHORTEST, LONGEST = 10, 200
DAYS = 30                           # how long a login lasts
MOST_LOGINS = 50
TRIES, LOCKED = 5, 60               # wrong passwords from one address, and the seconds it then waits
COOKIE = "studio_login"
LOCAL = {"localhost", "127.0.0.1", "::1"}
# Set by proxies and tunnels: the sender is then not the computer that the connection comes from.
FORWARDED = ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-real-ip", "cf-connecting-ip", "via")
_lock = threading.Lock()
_state: tuple = (None, {})          # (the file's time, number and size, its contents)
_tries: dict[str, list] = {}        # address -> [wrong ones in a row, locked until]
_key = secrets.token_bytes(32)
_good: set[str] = set()             # keyed hashes of a password that was right, so that programs need no scrypt each time


class Refused(Exception):
    """The message is shown to the user."""


def _path() -> Path:
    return chats.FOLDER / "password.json"


def _read() -> dict:
    global _state
    try:
        st = _path().stat()
        at = (st.st_mtime_ns, st.st_ino, st.st_size)        # two changes can get the same time
    except FileNotFoundError:
        return {}
    if _state[0] != at:
        _good.clear()
        _state = (at, json.loads(_path().read_text()))      # damaged: an error, never an open door
    return _state[1]


def _read_or_nothing() -> dict:
    try:
        return _read()
    except ValueError:              # damaged: a new password repairs it
        return {}


def _write(d: dict) -> None:
    global _state
    chats._write(_path(), json.dumps(d))
    _state = (None, {})             # read it again


def _hash(password: str, salt: str) -> str:
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2 ** 15, r=8, p=1, maxmem=2 ** 26).hex()


def exists() -> bool:
    return bool(_read().get("hash"))


def needed(at_computer: bool = False) -> bool:
    d = _read()
    return bool(d.get("hash")) and d.get("on", True) and (not at_computer or d.get("here", False))


def here() -> bool:
    return bool(_read().get("here"))


def choose(on: bool | None = None, here: bool | None = None) -> None:
    with _lock:
        d = _read()
        if not d.get("hash"):
            raise Refused("Set a password first")
        _write({**d, **({} if on is None else {"on": on}), **({} if here is None else {"here": here})})


def set_password(password: str, here: bool | None = None) -> None:
    """Turns it on, and ends every login."""
    if not SHORTEST <= len(password) <= LONGEST:
        raise Refused(f"Use {SHORTEST} to {LONGEST} characters")
    salt = secrets.token_hex(16)
    with _lock:
        _write({"salt": salt, "hash": _hash(password, salt), "logins": {}, "on": True,
                "here": bool(_read_or_nothing().get("here")) if here is None else here})
        _good.clear()


def remove() -> None:
    with _lock:
        _path().unlink(missing_ok=True)
        _good.clear()


def right(password: str, who: str) -> bool:
    """Whether this is the password. Refused after too many wrong ones from the same address."""
    d, short = _read(), hashlib.blake2b(password.encode(), key=_key).hexdigest()
    if not d.get("hash"):
        return False
    if short in _good:
        _tries.pop(who, None)
        return True
    with _lock:                     # one at a time, so that guessing in parallel does not help
        now, (wrong, until) = time.time(), _tries.get(who, (0, 0))
        if until > now:
            raise Refused(f"Too many wrong passwords. Try again in {int(until - now) + 1} seconds")
        if len(password) <= LONGEST and secrets.compare_digest(_hash(password, d["salt"]), d["hash"]):
            _tries.pop(who, None)
            _good.add(short)
            return True
        for k in [k for k, (_, t) in _tries.items() if t and t < now - 3600] if len(_tries) > 1000 else []:
            del _tries[k]
        _tries[who] = [wrong + 1, now + LOCKED if wrong + 1 >= TRIES else 0]
        return False


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_login() -> str:
    token, now = secrets.token_urlsafe(32), time.time()
    with _lock:
        d = _read()
        logins = {k: t for k, t in d.get("logins", {}).items() if t > now}
        while len(logins) >= MOST_LOGINS:
            del logins[min(logins, key=logins.get)]
        _write({**d, "logins": {**logins, _digest(token): now + DAYS * 86400}})
    return token


def logged_in(token: str) -> bool:
    return bool(token) and _read().get("logins", {}).get(_digest(token), 0) > time.time()


def log_out(token: str) -> None:
    with _lock:
        d = _read()
        if d.get("logins", {}).pop(_digest(token), None):
            _write(d)


def local(client: str, headers) -> bool:
    """Whether a request was made on this computer itself."""
    try:
        name = urlsplit("//" + headers.get("host", "")).hostname
    except ValueError:
        return False
    return client in ("127.0.0.1", "::1") and name in LOCAL and not any(h in headers for h in FORWARDED)


def same_account(client, server) -> bool:
    """Whether a connection made on this computer comes from the account that Studio runs as. The kernel knows
    which account opened each connection. Other accounts of this computer can open the page too."""
    try:
        here, there = ((ipaddress.ip_address(a[0]), a[1]) for a in (client, server))
        rows = [line.split() for f in ("/proc/net/tcp", "/proc/net/tcp6") for line in Path(f).read_text().splitlines()[1:]]
    except (OSError, ValueError, TypeError, IndexError):
        return False

    def spelled(ip, port):
        words = [ip.packed[i:i + 4][::-1].hex().upper() for i in range(0, len(ip.packed), 4)]
        return {f"{''.join(words)}:{port:04X}"} | ({f"0000000000000000FFFF0000{words[0]}:{port:04X}"} if ip.version == 4 else set())

    ours, theirs = spelled(*here), spelled(*there)
    return {r[7] for r in rows if r[1] in ours and r[2] in theirs} == {str(os.getuid())}


def sender(client: str) -> str:
    """The address that wrong passwords count for. One IPv6 connection has many addresses."""
    return ":".join(client.split(":")[:4]) if ":" in client else client


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Local LLM Studio</title><style>
:root { color-scheme: light dark; } body { font: 16px/1.5 system-ui, sans-serif; display: grid; place-items: center; min-height: 90vh; margin: 0; }
form { width: min(320px, 88vw); display: grid; gap: 12px; } h1 { font-size: 20px; margin: 0; } p { margin: 0; min-height: 1.5em; }
input, button { font: inherit; padding: 10px 12px; border-radius: 8px; border: 1px solid #8888; width: 100%; box-sizing: border-box; }
button { background: #5b4bd6; color: #fff; border: 0; cursor: pointer; }</style>
<form><h1>Local LLM Studio</h1><label for="p">Password</label><input id="p" type="password" autocomplete="current-password" autofocus required>
<button>Log in</button><p role="alert"></p><details><summary>Forgot it?</summary><p>On the computer, open a terminal in Studio's folder and run<br><code>xpu-env/bin/python server/access.py</code></p></details></form><script>
document.forms[0].onsubmit = async e => { e.preventDefault(); const say = document.querySelector('[role=alert]'); say.textContent = '';
  try { const r = await fetch('/login', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({password: p.value})});
    const d = await r.json(); if (d.ok) location.reload(); else { say.textContent = d.error; p.select(); } } catch { say.textContent = 'The server did not answer.'; } };
</script></html>"""


if __name__ == "__main__":
    if sys.argv[1:] == ["remove"]:
        remove()
        print("The password was removed.")
    else:
        from getpass import getpass
        first = getpass("New password: ")
        if first != getpass("Again: "):
            sys.exit("They are not the same.")
        try:
            set_password(first)
        except Refused as exc:
            sys.exit(str(exc))
        print("The password is set. It works right away.")
