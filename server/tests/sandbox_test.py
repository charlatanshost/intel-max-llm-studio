"""
Programs that try to get out of the sealed container, or to use up the computer. Uses the real container.
Run: python server/tests/sandbox_test.py
"""
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sandbox                                                    # noqa: E402
import swarm_files as sf                                          # noqa: E402

if why := sandbox.problem():
    sys.exit(f"skipped: {why}")
sf.BASE = Path(tempfile.mkdtemp()) / "files"; sf.create("Box"); box = sf.Folder("Box")
(box.root / "sub").mkdir(); (box.root / "sub/a.py").write_text("print(6*7)\n"); (box.root / ".env").write_text("SECRET\n")
outside = sf.BASE.parent / "outside.txt"; outside.write_text("OUTSIDE\n"); os.symlink(outside, box.root / "link.txt")
go = lambda command, stop=None: sandbox.run(command, box, stop or threading.Event())
server = socket.create_server(("127.0.0.1", 0)); port = server.getsockname()[1]
sandbox._places = threading.Semaphore(4)


def works():
    assert go("python3 sub/a.py") == ("ended with exit code 0", "42")
    assert go("echo bad >&2; exit 3") == ("ended with exit code 3", "bad")
    assert go("cat")[1] == "", "no input to wait for"
    end, out = go("ls -A . sub"); assert "link.txt" not in out and ".env" not in out and "a.py" in out, out


def files_are_safe():
    go("rm -rf sub; echo changed > sub.txt; echo x > new.txt")
    assert sorted(p.name for p in box.root.iterdir()) == [".env", "link.txt", "sub"] and (box.root / "sub/a.py").read_text() == "print(6*7)\n"
    end, out = go(f"cat {outside}; ls /srv /home /root /mnt /media; touch /etc/x /usr/x; ls -A /work/..")
    assert "OUTSIDE" not in out and out.count("Read-only") == 2, out


def no_way_out():
    end, out = go(f"python3 -c \"import socket; socket.create_connection(('127.0.0.1', {port}), 3)\" 2>&1 | tail -1; "
                  "python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\" 2>&1 | tail -1; cat /proc/net/dev | tail -n +3")
    assert "refused" in out and "unreachable" in out and [x.split(":")[0].strip() for x in out.split("\n")[2:]] == ["lo"], out
    end, out = go("ls /dev/dri /dev/kfd /dev/nvidia0 2>&1 | grep -c 'No such'; id; hostname; env; cat /etc/resolv.conf; grep -E 'CapEff|NoNewPrivs|Seccomp:' /proc/self/status; "
                  "unshare -Ur true && echo NAMESPACE; unshare -m true && echo NAMESPACE; mount -t tmpfs x /mnt 2>&1; ps 2>/dev/null; ls /proc | grep -c '^[0-9]'")
    assert out.startswith("3\n") and "CapEff:\t0000000000000000" in out and "NoNewPrivs:\t1" in out and "Seccomp:\t2" in out, out
    assert os.uname().nodename not in out and os.path.basename(os.path.expanduser("~")) not in out and "nameserver" not in out and "XDG" not in out, out
    assert "uid=65534" in out and "NAMESPACE" not in out and out.count("unshare failed") == 2 and int(out.split("\n")[-1]) < 12, out


    # The same directly: clone with a new user namespace, clone3, io_uring.
    end, out = go("python3 -c 'import ctypes; c = ctypes.CDLL(None, use_errno=True)\nfor a in ((56, 0x10000011, 0, 0, 0, 0), (435, 0, 0), (425, 1, 0)): print(c.syscall(*a), ctypes.get_errno())'")
    assert out == "-1 38\n-1 38\n-1 38", out


def ordinary_programs_work():
    end, out = go("""python3 -c '
import threading, subprocess, multiprocessing, sqlite3, asyncio, tempfile
t = threading.Thread(target=lambda: print("thread")); t.start(); t.join()
print(subprocess.run(["echo", "child"], capture_output=True, text=True).stdout.strip())
if __name__ == "__main__":
    with multiprocessing.get_context("fork").Pool(2) as p: print(sum(p.map(abs, [-1, -2])))
print(sqlite3.connect("t.db").execute("select 5").fetchone()[0]); asyncio.run(asyncio.sleep(0)); tempfile.TemporaryFile()
'""")
    assert (end, out) == ("ended with exit code 0", "thread\nchild\n3\n5"), (end, out)


def limits():
    end, out = go("python3 -c 'x = bytearray(3 << 30); print(len(x))'; echo went on $?"); assert "3221225472" not in out and "137" in out, (end, out)
    end, out = go("exec python3 -c 'x = bytearray(3 << 30); print(len(x))'"); assert "memory" in end, (end, out)
    end, out = go("python3 -c '\nimport os, time\nn = 0\ntry:\n  while n < 1000:\n    if os.fork() == 0: time.sleep(9); os._exit(0)\n    n += 1\nexcept OSError: print(\"stopped\", n)'")
    assert "stopped" in out and int(out.split()[-1]) < 128, out
    end, out = go("dd if=/dev/zero of=big bs=1M count=900 2>&1"); assert "No space" in out, out


def much_output():
    end, out = go("echo first; head -c 30000000 /dev/zero | tr '\\0' x; echo; echo last")
    assert out.startswith("first") and out.endswith("last") and "left out" in out and len(out) < 90_000 and end.endswith("0"), (end, len(out))


def stopping():
    """The page is closed: nothing goes on running."""
    stop, t0 = threading.Event(), time.time(); threading.Timer(1.5, stop.set).start()
    assert go("trap '' TERM; (sleep 77 &) ; while :; do :; done", stop) is None and time.time() - t0 < 15
    assert subprocess.run(["pgrep", "-f", "sleep 77"], capture_output=True).stdout == b""


def too_long():
    end, out = go("trap '' TERM; echo begun; while :; do sleep 1; done"); assert "stopped after" in end and out == "begun", (end, out)


sandbox.SECONDS = 8
checks = [works, files_are_safe, no_way_out, ordinary_programs_work, limits, much_output, stopping, too_long]
with ThreadPoolExecutor(4) as pool:
    for f, r in [(f, pool.submit(f)) for f in checks]:
        r.result(); print("ok", f.__name__)
for bad in ("", "a\x00b", "x" * 30_000):
    try:
        go(bad); raise SystemExit("should be refused")
    except sf.Refused:
        pass
left = subprocess.run(["podman", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True, env=sandbox._env()).stdout
assert "swarm-box-" not in left, left
print("all passed")
