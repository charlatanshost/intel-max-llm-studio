"""The password. Run: python server/tests/access_test.py"""
import json, os, stat, sys, tempfile, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import access as a
import chats

chats.FOLDER = Path(tempfile.mkdtemp()) / "chats"; GOOD = "correct horse é"


def refused(f, *x):
    try: f(*x)
    except a.Refused as e: return str(e)
    raise AssertionError("should be refused")


assert not a.needed() and not a.right("", "x") and not a.logged_in("") and not a.logged_in("x")
assert "characters" in refused(a.set_password, "short") and "characters" in refused(a.set_password, "x" * 500) and not a.needed()
a.set_password(GOOD); f = chats.FOLDER / "password.json"
assert a.needed() and GOOD.split()[0] not in f.read_text() and stat.S_IMODE(f.stat().st_mode) == 0o600
assert a.right(GOOD, "x") and not a.right("wrong password", "x") and not a.right("", "x") and not a.right("x" * 10 ** 6, "x")
t0 = time.time(); assert all(a.right(GOOD, "x") for _ in range(500)) and time.time() - t0 < 1, "programs are not slowed down"
# Five wrong ones lock that address only, also when they come at once, and the right one has to wait too.
got = []; T = [threading.Thread(target=lambda i=i: got.append(a.right(f"guess number {i}", "bad") if not a._tries.get("bad", [0, 0])[1] else None)) for i in range(5)]
[t.start() for t in T], [t.join() for t in T]
assert not any(got) and "Too many" in refused(a.right, "another guess", "bad"); a._good.clear()
assert "Too many" in refused(a.right, GOOD, "bad") and a.right(GOOD, "other"); a._tries["bad"][1] = time.time() - 1; a._good.clear(); assert a.right(GOOD, "bad")
# Logins last over a restart, end on logout, with a new password, and by age. The file holds no usable token.
t, u = a.new_login(), a.new_login(); a._state = (None, {})
assert a.logged_in(t) and a.logged_in(u) and t not in f.read_text() and not a.logged_in(a._digest(t))
a.log_out(t); assert not a.logged_in(t) and a.logged_in(u)
d = json.loads(f.read_text()); d["logins"][a._digest(u)] = 1; a._write(d); assert not a.logged_in(u)
u = a.new_login(); [a.new_login() for _ in range(a.MOST_LOGINS)]; assert len(json.loads(f.read_text())["logins"]) == a.MOST_LOGINS and not a.logged_in(u)
u = a.new_login(); a.set_password("another password"); assert not a.logged_in(u) and not a.right(GOOD, "x") and a.right("another password", "x")
many = [a.new_login() for _ in range(30)]; assert all(a.logged_in(x) for x in many), "none is lost when they come quickly"
# Off and on again keeps the password and the logins. This computer is only asked if that was chosen.
u = a.new_login(); assert a.needed() and not a.needed(True) and not a.here()
a.choose(on=False); assert a.exists() and not a.needed() and not a.needed(True) and a.right("another password", "x")
a.choose(on=True); assert a.needed() and a.logged_in(u); a.choose(here=True); assert a.needed(True) and a.here(); a.choose(on=False); assert not a.needed(True) and a.here()
a.set_password(GOOD); assert a.needed(True) and a.here(), "a new password turns it on and keeps the choice"
a.set_password(GOOD, False); assert not a.needed(True)
# Only a direct connection under a local name is this computer.
L = lambda c, **h: a.local(c, {k.replace("_", "-"): v for k, v in h.items()})
assert L("127.0.0.1", host="localhost:8001") and L("::1", host="[::1]:8001")
assert not L("127.0.0.1", host="evil.example") and not L("192.0.2.5", host="localhost") and not L("127.0.0.1", host="") and not L("127.0.0.1", host="[")
assert not any(L("127.0.0.1", host="localhost", **{h.replace("-", "_"): "1.2.3.4"}) for h in a.FORWARDED)
# A damaged file is an error, never no password.
f.write_text("{"); os.utime(f, (1, 1))
try: a.needed(); raise SystemExit("open door")
except ValueError: pass
a.set_password(GOOD); assert a.right(GOOD, "x"), "a new password repairs it"
a.remove(); assert not a.needed() and not a.exists() and "first" in refused(a.choose, True)
print("all passed")
