"""A report about a problem, to attach to a GitHub issue. It only reads, and it does not touch the card.

It is meant for strangers, so two things keep private matters out. Only listed kinds of lines are taken: nothing from
chats, documents, searches, logins or downloads, and of commands only the program's name. Then names of accounts and of the
computer, folders, network addresses, keys and serial numbers are replaced. Neither is perfect, so the page shows the
whole text, which can be changed, before it is saved."""
import ipaddress
import os
import platform
import pwd
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNIT = "local-llm-xpu"
# Not in it: programs stopped at the memory limit of their own container, which is how the swarm's container is meant to work.
EVENTS = ("error", "model", "speed", "card")           # the kinds of Studio's activity that may go in
STARTS = 6                                      # of the computer, to look back at
KERNEL = re.compile(r"Hardware Error|BERT: Error|AER:|\bmce:|\bBUG:|\bOops|\bRIP: 0010|(?<!cgroup )out of memory: Kill|lockup|blocked for more than|"
                    r"i915.*(\*ERROR\*|\berror|fail|hang|reset|timed? ?out|wedged)", re.I)
ENGINE = re.compile(r"UR_RESULT|device lost|out of memory|failed to (allocate|load)|GGML_ASSERT|ggml_abort|SYCL.*(exception|error)|Exception caught", re.I)
PACKAGES = ("intel-i915-dkms", "xpu-smi", "intel-opencl-icd", "libze1", "libze-intel-gpu1", "libigc2", "intel-igc-cm", "intel-fw-gpu", "podman")


def _run(*cmd: str, seconds: int = 15) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=seconds, env={**os.environ, "LC_ALL": "C.UTF-8"}).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _read(path) -> str:
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError:
        return ""


# ---------- keeping private things out ----------
def _people() -> list[str]:
    """Accounts of people, and their full names."""
    out = []
    for p in pwd.getpwall():
        if 1000 <= p.pw_uid < 60000:
            full = p.pw_gecos.split(",")[0].strip()
            out += [p.pw_name, full, *(w for w in full.split() if len(w) > 3)]
    return [x for x in dict.fromkeys(out) if len(x) > 2]


def scrub(text: str, secrets=(), people=None, computer: str | None = None) -> str:
    computer = platform.node() if computer is None else computer
    for s in sorted({s for s in secrets if s and len(s) > 3}, key=len, reverse=True):
        text = text.replace(s, "<private>")
    text = re.sub(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b", "<email>", text)
    text = re.sub(r"\b(hf_|gh[a-z]_|github_pat_|sk-)[\w-]{8,}", "<key>", text)
    text = re.sub(r"(?i)\b(bearer|token|password|api[_-]?key|secret)(\"?\s*[=:]\s*|\s+)\"?[^\s\"]{6,}", r"\1 <private>", text)
    text = text.replace(str(ROOT), "<studio>")
    text = re.sub(r"/(home|media|mnt|run/user)/[^\s:'\"),]+", lambda m: f"/{m[1]}/<private>", text)
    for name in {computer, computer.split(".")[0]} - {"", "localhost"}:
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "<computer>", text, flags=re.I)
    for name in sorted(_people() if people is None else people, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "<name>", text)
    text = re.sub(r"\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b|\b[0-9a-f]{32}\b", "<id>", text, flags=re.I)
    text = re.sub(r"\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b", "<network card>", text, flags=re.I)
    text = re.sub(r"(?i)\b(serial(?: number)?|s/n)\s*[:=]?\s+?\S*\d\S*", r"\1 <private>", text)

    def address(m):
        try:
            ip = ipaddress.ip_address(m[0])
        except ValueError:
            return m[0]
        return m[0] if ip.is_loopback or ip.is_unspecified else "<address>"

    text = re.sub(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w-]|\.\d)", address, text)
    return re.sub(r"(?<![\w:.])[0-9a-f]{0,4}(?::[0-9a-f]{0,4}){2,7}(?![\w:])", address, text, flags=re.I)


# ---------- the parts ----------
def _versions() -> list[str]:
    system = next((x.split("=", 1)[1].strip('"') for x in _read("/etc/os-release").splitlines() if x.startswith("PRETTY_NAME=")), "?")
    packages = dict(x.split(" ", 1) for x in _run("dpkg-query", "-W", "-f", "${Package} ${Version}\n", *PACKAGES).splitlines() if x.count(" ") == 1 and x[-1] != " ")
    commit = _run("git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT), "log", "-1", "--format=%h %cs").strip()
    changed = _run("git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT), "status", "--porcelain", "-uno").strip()
    return [f"Studio: {commit or 'version not known'}" + (", with local changes" if changed else ""), f"System: {system}, kernel {platform.release()}",
            f"Driver i915: {_read('/sys/module/i915/version') or 'the one that comes with the kernel'}",
            *(f"{k}: {v}" for k, v in packages.items())]


def _computer() -> list[str]:
    info = _read("/proc/cpuinfo")
    cpu = re.search(r"^model name\s*:\s*(.+)$", info, re.M)
    code = [m[1] if (m := re.search(rf"^{k}\s*:\s*(\S+)$", info, re.M)) else "?" for k in ("cpu family", "model", "stepping")]
    ram = re.search(r"^MemTotal:\s*(\d+)", _read("/proc/meminfo"), re.M)
    dmi = {k: _read(f"/sys/class/dmi/id/{k}") for k in ("board_vendor", "board_name", "bios_version", "bios_date")}
    return [f"Board: {dmi['board_vendor']} {dmi['board_name']}, BIOS {dmi['bios_version']} of {dmi['bios_date']}",
            f"Processor: {cpu[1] if cpu else platform.machine()} (family {code[0]}, model {code[1]}, stepping {code[2]}), {os.cpu_count()} threads",
            f"Memory: {int(ram[1]) / 2 ** 20:.0f} GB" if ram else "Memory: ?"]


def _card(card: dict | None) -> list[str]:
    if not card:
        return ["No Intel Max card was found."]
    gb = lambda b: "?" if b is None else f"{b / 2 ** 30:.1f} GB"         # noqa: E731
    link = card.get("link") or {}
    card = {k: "?" if v is None and k not in ("memory_used", "memory_total") else v for k, v in card.items()}
    rows = [f"{card['name']} at {card['pci']}, driver {card['driver']}",
            f"Memory: {gb(card['memory_used'])} of {gb(card['memory_total'])} used, power {card['power_w']} of {card['power_limit_w']} W, clock {card['clock_mhz']} of {card['clock_max_mhz']} MHz, "
            f"core {card['temp_core']} °C, memory {card['temp_memory']} °C",
            f"Slot: {link.get('speed')} x{link.get('width')}, the card supports {link.get('max_speed')} x{link.get('max_width')}", f"Health: {card['health']['state']}"]
    rows += [f"- {c['state']}: {c['text']}" for c in card["health"]["checks"]]
    programs = Counter()
    for p in card["programs"] if isinstance(card.get("programs"), list) else []:
        programs["Studio" if p["ours"] else "another program"] += p["memory"]           # what else runs here is nobody's business
    return rows + [f"Memory held by {k}: {gb(v)}" for k, v in programs.items() if v > 2 ** 28]


def ended(tail: str) -> str:
    """How a run of the computer ended, from the last lines of its log."""
    if "Journal stopped" in tail:
        return "shut down normally"
    return "stopped without shutting down (a freeze, a crash, a reset or lost power)"


def _starts() -> tuple[list[str], list[tuple[int, str]]]:
    """How the last runs of the computer ended, and which of them ended badly: their numbers (-1 is the one before this) and when."""
    boots = [m for x in _run("journalctl", "--list-boots", "--no-pager").splitlines() if (m := re.match(r"\s*(-?\d+) \S+ (.+)$", x))]
    boots = [(int(m[1]), re.findall(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", m[2])) for m in boots][-STARTS:]
    rows, bad = [], []
    for n, times in boots:
        if len(times) != 2:
            continue
        if n == 0:
            rows.append(f"{times[0]} until now")
            continue
        how = ended(_run("journalctl", "-b", str(n), "-n", "5", "-o", "cat", "--no-pager"))
        if "without" in how:
            bad.append((n, times[1]))
        rows.append(f"{times[0]} to {times[1]}: {how}")
    return rows, bad


def _kernel(boot: int, most: int = 90) -> list[str]:
    rows = [x for x in _run("journalctl", "-k", "-b", str(boot), "-o", "short-iso", "--no-pager", seconds=25).splitlines() if KERNEL.search(x)]
    rows = [re.sub(r"^(\d{4}-\d\d-\d\d)T(\d\d:\d\d:\d\d)\S* \S+ kernel: ", r"\1 \2 ", x)[:300] for x in rows]
    rows = [re.sub(r"(in context )\S+?(\[\d+\])|(Killed process \d+ \()[^)]*", lambda m: f"{m[1] or m[3]}<program>{m[2] or ''}", x) for x in rows]
    return rows[:most // 2] + [f"({len(rows) - most} lines left out)"] + rows[-(most // 2):] if len(rows) > most else rows


def meaning(lines: list[str]) -> list[str]:
    """In plain words, what a fatal PCIe record says that only shows in its bits."""
    out = []
    for x in lines:
        if m := re.search(r"^(\S+ \S+) .*TLP Header: ([0-9a-f]{8}) ([0-9a-f]{8})", x):
            first, second = int(m[2], 16), int(m[3], 16)
            kind = {0x40: "a write to memory", 0x60: "a write to memory", 0x00: "a read from memory", 0x20: "a read from memory", 0x4A: "an answer with data"}.get(first >> 24, "a transfer")
            bad = ", which its sender had marked as bad data (poisoned)" if first >> 14 & 1 else ""
            sender = f"{second >> 24:02x}:{second >> 19 & 31:02x}.{second >> 16 & 7}"
            out.append(f"In plain words, the PCIe record of {m[1]}: {kind} sent by the device at {sender}{bad}.")
    return out


def _studio(events: list[dict]) -> list[str]:
    """What Studio noted, also before its last restart if it runs as a service."""
    rows = []
    for x in _run("journalctl", "-u", UNIT, "-g", rf"^\[({'|'.join(EVENTS)})\] ", "-n", "60", "-o", "short-iso", "--no-pager").splitlines():
        if m := re.match(r"(\S{10})T(\S{8})\S* \S+ [^:]*: \[(\w+)\] (.*)", x):
            if m[3] in EVENTS:
                rows.append(f"{m[1]} {m[2]} {m[3]}: {m[4]}")
    rows.sort()                             # a search in the system log gives the newest first
    rows = rows or [f"{time.strftime('%F %T', time.localtime(e['at']))} {e['kind']}: {e['text']}" for e in events if e["kind"] in EVENTS]
    return [x[:400] for x in rows[-40:]]


def _engine() -> list[str]:
    out = []
    for log in sorted(Path(__file__).parent.glob("llama-server*.log")):
        out += [f"{log.name}: {x[:300]}" for x in _read(log).splitlines() if ENGINE.search(x)][-15:]
    return out


def card_log(text: str, before: str | None = None, most: int = 60) -> list[str]:
    """The end of the card log, or the end before a time. Commands are cut to the program's name."""
    out = []
    for x in text.splitlines():
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (\w+) +(.*)", x)
        if not m or (before and m[1] >= before):
            continue
        kind, what = m[2], m[3]
        if kind in ("run", "ended", "opened", "closed"):
            name = re.match(r"(?:exit -?\d+: |\d+ )?(\S+)", what)
            what = (re.match(r"exit -?\d+", what) or [""])[0] + " " + Path(name[1]).name if name else "?"
        elif kind == "studio" and not what.startswith(tuple(f"{e}:" for e in EVENTS)):
            continue
        elif kind not in ("card", "slowed", "normal", "heat", "errors", "kernel", "start", "stop", "studio"):
            continue
        out.append(f"{m[1]} {kind:<8} {what.strip()[:300]}")
    return out[-most:]


def make(card: dict | None, loaded: list[str], events: list[dict], secrets=()) -> str:
    log = Path(__file__).with_name("card.log")
    # Its older part too, because the log starts over when it is large.
    logged = _read(log.with_name(log.name + ".1.log")) + "\n" + _read(log)
    with ThreadPoolExecutor(6) as pool:
        starts, now, studio, versions = pool.submit(_starts), pool.submit(_kernel, 0), pool.submit(_studio, events), pool.submit(_versions)
        rows, bad = starts.result()
        bad = bad[-3:]
        then = list(pool.map(lambda b: _kernel(b[0], 40), bad))
    parts = [("What happened", None), ("Card", _card(card) + [f"Loaded: {', '.join(loaded) or 'nothing'}"]), ("Computer", _computer()), ("Versions", versions.result()),
             ("How the computer's last runs ended", rows or ["The system log cannot be read. Its readers are in the group adm or systemd-journal."])]
    for (_, end), lines in zip(bad, then):
        parts.append((f"System log before it stopped at {end}", meaning(lines) + lines or ["Nothing about the card or the hardware"]))
        if before := card_log(logged, end, 40):
            parts.append((f"Card log before it stopped at {end}", before))
    if bad and not any(t.startswith("Card log before") for t, _ in parts):
        parts.append(("Card log before it stopped", ["None from that time. server/tests/card-log.py can keep one"]))
    parts += [("System log since the last start", meaning(now.result()) + now.result() or ["Nothing about problems with the card or the hardware"]), ("Studio", studio.result() or ["Nothing noted"]),
              ("Engine", _engine() or ["No errors"]), ("Card log now", card_log(logged, most=15) or ["No card log. server/tests/card-log.py can keep one"])]
    out = [f"# Studio problem report, {time.strftime('%F %H:%M')}"]
    for title, lines in parts:
        out.append(f"## {title}\n\n" + ("(Write here what you did, what you expected and what happened.)" if lines is None else "```\n" + "\n".join(lines).replace("```", "'''") + "\n```"))
    return scrub("\n\n".join(out) + "\n", secrets)
