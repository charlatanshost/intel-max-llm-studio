"""
Runs the programs that swarm workers write, in a sealed container.

The container (Podman, without root) has no network, no graphics card, no rights and a read-only
system. It gets a copy of the folder's files in memory, so the real ones are never touched, and
everything in it is thrown away at the end. systemd holds it to fixed limits. The kernel is shared
with the computer, so this is a strong fence and not a separate machine.
"""

import io
import json
import os
import secrets
import shutil
import subprocess
import tarfile
import threading
import time

import swarm_files

IMAGE = "docker.io/library/python@sha256:c0f2c86bffc717a7b42cb53ff6022ff5f51f25f355ef496fca4b06b316e78fcd"  # 3.12-slim
SECONDS = 60
MEMORY = 2                          # GB, with the files
LARGEST_COPY = 100 * 1024 ** 2      # bytes of all files
KEEP = 40_000                       # bytes of the start and of the end of the output
_places = threading.Semaphore(2)

# Podman's list of allowed system calls also lets a program make a user namespace, in which it is root and
# can reach much more of the kernel. Test programs do not need that, nor mounts, tracing or kernel keys.
FILTERS = ("/etc/containers/seccomp.json", "/usr/share/containers/seccomp.json")
NOT_ALLOWED = {"unshare", "setns", "clone", "clone3", "mount", "mount_setattr", "move_mount", "umount", "umount2", "open_tree", "fsopen",
               "fsconfig", "fsmount", "fspick", "pivot_root", "chroot", "keyctl", "add_key", "request_key", "ptrace",
               "process_vm_readv", "process_vm_writev", "bpf", "perf_event_open", "userfaultfd", "io_uring_setup",
               "io_uring_enter", "io_uring_register"}
NEW_NAMESPACES = 0x7E020080

TOOL = {"type": "function", "function": {
    "name": "run_command",
    "description": f"Run a command in a sealed Linux container with Python 3.12 (standard library only) and a shell. It starts in a "
                   "fresh copy of the folder, with the files as they are saved now. No internet and no input. Files it "
                   f"makes are thrown away, so print what you need. It is stopped after {SECONDS} seconds.",
    "parameters": {"type": "object", "required": ["command"], "properties": {
        "command": {"type": "string", "description": "For example: python3 test.py. Inside python3 -c \"...\" use only single quotes."}}}}}


def _env() -> dict:
    """Nothing of the server's own environment. The service has no login session, so it is named here."""
    return {"PATH": "/usr/bin:/bin", "HOME": os.path.expanduser("~"), "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}"}


def _quiet(*cmd, wait: float = 15) -> bool:
    try:
        return subprocess.run(cmd, env=_env(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=wait).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _filter() -> str:
    """Writes the stricter list and gives its path."""
    rules = json.loads(open(next(f for f in FILTERS if os.path.exists(f))).read())
    if rules["defaultAction"] != "SCMP_ACT_ERRNO":
        raise ValueError("this list allows what it does not name")
    for rule in rules["syscalls"]:
        if rule["action"] == "SCMP_ACT_ALLOW":
            rule["names"] = [n for n in rule["names"] if n not in NOT_ALLOWED]
    rules["syscalls"] = [r for r in rules["syscalls"] if r["names"]]
    # Threads and processes, but no namespaces. clone3 then says "not known", and programs use clone.
    rules["syscalls"].append({"names": ["clone"], "action": "SCMP_ACT_ALLOW",
                              "args": [{"index": 0, "value": NEW_NAMESPACES, "valueTwo": 0, "op": "SCMP_CMP_MASKED_EQ"}]})
    path = f"{_env()['XDG_RUNTIME_DIR']}/local-llm-seccomp.json"
    tmp = f"{path}.{secrets.token_hex(4)}"
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump(rules, f)
    os.replace(tmp, path)
    return path


def problem() -> str:
    """Why programs cannot be run here, or nothing."""
    if os.getuid() == 0:
        return "The server runs as root. Run it as a normal user."
    if not shutil.which("podman", path=_env()["PATH"]) or not shutil.which("systemd-run", path=_env()["PATH"]):
        return "Podman is not installed. Run ./setup.sh to add it."
    if not os.path.exists(f"{_env()['XDG_RUNTIME_DIR']}/bus"):
        return "The account that runs the server is not logged in. Run ./setup.sh, so that this also works without a login."
    if not _quiet("podman", "image", "exists", IMAGE):
        return "The container is not downloaded yet. Run ./setup.sh to add it."
    return ""


def _copy(files) -> tuple[bytes, list[str]]:
    """The folder's files as a tar archive, and those that are left out."""
    out, left_out, total = io.BytesIO(), [], 0
    with tarfile.open(fileobj=out, mode="w") as tar:
        for path, size in files.files():
            try:
                # Size first: this also refuses links and whatever leads out of the folder.
                data = files._bytes(files._parts(path)) if total + size <= LARGEST_COPY else None
            except (swarm_files.Refused, OSError):
                data = None
            if data is None or total + len(data) > LARGEST_COPY:
                left_out.append(path)
                continue
            total += len(data)
            info = tarfile.TarInfo(path)
            info.size, info.mode, info.mtime = len(data), 0o755, int(time.time())
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue(), left_out


class _Output(threading.Thread):
    """Reads everything and keeps the start and the end."""

    def __init__(self, pipe):
        super().__init__(daemon=True)
        self.pipe, self.head, self.tail, self.size = pipe, b"", b"", 0
        self.start()

    def run(self):
        while data := self.pipe.read1(65536):
            self.size += len(data)
            room = KEEP - len(self.head)
            self.head += data[:room]
            self.tail = (self.tail + data[room:])[-KEEP:] if len(data) > room else self.tail


def _command(name: str, mark: str, command: str, rules: str) -> list[str]:
    limits = {"MemoryMax": f"{MEMORY}G", "MemorySwapMax": "0", "TasksMax": "128", "CPUQuota": "400%", "CPUWeight": "20",
              "RuntimeMaxSec": str(SECONDS + 20), "TimeoutStopSec": "2", "OOMPolicy": "continue",     # "kill" would also show a warning on the desktop
              "OOMScoreAdjust": "900"}
    return ["systemd-run", "--user", "--pipe", "--wait", "--collect", "--quiet", f"--unit={name}",
            *[f"--property={k}={v}" for k, v in limits.items()],
            "podman", "run", "--rm", "--interactive", "--pull=never", f"--name={name}",
            # Without a group of its own it stays in the one that has the limits.
            "--cgroups=disabled", "--log-driver=none",
            "--network=none", "--no-hosts", "--http-proxy=false", "--volume=/dev/null:/etc/resolv.conf:ro",
            "--hostname=box", "--read-only", "--cap-drop=all", "--security-opt=no-new-privileges", f"--security-opt=seccomp={rules}",
            "--user=65534:65534", "--passwd=false", "--env=HOME=/tmp", "--env=PYTHONUNBUFFERED=1",
            "--tmpfs=/work:rw,exec,nosuid,nodev,size=512m,mode=1777", "--workdir=/work", IMAGE,
            "sh", "-c", 'tar x -m --no-same-owner && echo "$1" && exec timeout -k 2 "$2" sh -c "$3" </dev/null 2>&1',
            "sh", mark, str(SECONDS), command]


def run(command, files, stop: threading.Event) -> tuple[str, str] | None:
    """(how it ended, its output), or None if the swarm was stopped."""
    command = str(command or "").strip()
    if not command or "\x00" in command or len(command) > 20_000:
        raise swarm_files.Refused("Give one command of at most 20,000 characters, for example python3 test.py")
    while not _places.acquire(timeout=0.2):
        if stop.is_set():
            return None
    name, mark = f"swarm-box-{secrets.token_hex(6)}", secrets.token_hex(16)
    try:
        try:
            rules = _filter()
        except (OSError, ValueError, KeyError, StopIteration):
            raise swarm_files.Refused("The container has no list of allowed system calls, so nothing was run.") from None
        data, left_out = _copy(files)
        p = subprocess.Popen(_command(name, mark, command, rules), env=_env(), stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out, t0, clean = _Output(p.stdout), time.time(), False

        def feed():
            try:
                p.stdin.write(data)
                p.stdin.close()
            except OSError:
                pass            # it ended before it read everything
        threading.Thread(target=feed, daemon=True).start()
        try:
            while p.poll() is None:
                if stop.is_set():
                    return None
                if time.time() - t0 > SECONDS + 30:
                    break
                time.sleep(0.05)
            clean = p.poll() is not None
        finally:
            if not clean:
                _quiet("systemctl", "--user", "stop", f"{name}.service")
                p.kill()
                p.wait()
            _quiet("podman", "rm", "--force", "--ignore", "--time=0", name)
        out.join(5)
        took, code = time.time() - t0, p.returncode
    except OSError as exc:
        raise swarm_files.Refused(f"The container did not start: {exc.strerror}") from None
    finally:
        _places.release()
    began, _, head = out.head.partition(f"{mark}\n".encode())
    if not _:
        print(f"[swarm] container did not start: {out.head[-500:]!r}", flush=True)
        raise swarm_files.Refused("The container did not start, so nothing was run. Say so in your result.")
    if not clean or took > SECONDS and code in (124, 137):
        ended = f"was stopped after {SECONDS} seconds"
    elif code == 137:
        ended = f"was killed, most likely because it used more than {MEMORY} GB of memory"
    else:
        ended = f"ended with exit code {code}"
    gap = out.size - len(out.head) - len(out.tail)
    text = (head + (f"\n... ({gap:,} bytes left out) ...\n".encode() if gap > 0 else b"") + out.tail).decode("utf-8", "replace")
    if left_out:
        ended += f" (not copied, too large or not plain files: {', '.join(left_out[:5])}{' and more' if len(left_out) > 5 else ''})"
    return ended, text.strip()
