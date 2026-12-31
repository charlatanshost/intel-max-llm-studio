"""The problem report: that it says what matters and keeps private things out. Needs no card."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["CHATS_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report  # noqa: E402

# Taken out
clean = lambda t, *s: report.scrub(t, s, people=["Ada Example", "ada", "Example"], computer="tower7.home")  # noqa: E731
for text, gone in (("mail ada.x@mail.example.org now", "mail.example"), ("open /home/ada/My/x.gguf: failed", "ada"), ("ran in /media/ada/disk/x", "disk"), ("tower7 kernel, Tower7.home", "ower7"),
                   ("user ada and Ada Example", "Example"), ("from 192.0.2.44:5000", "192.0.2"), ("from 2001:db8::1:2 port 5", "db8"), ("fe80::1ff:fe23:4567", "4567"),
                   ("mac 3c:7c:3f:00:11:22", "3c:7c"), ("id 123e4567-e89b-12d3-a456-426614174000", "426614174000"), ("boot 0123456789abcdef0123456789abcdef", "abcdef"),
                   ("key hf_abcdefghijkl", "abcdefgh"), ("Authorization: Bearer abc123def456", "abc123"), ("password=hunter2hunter", "hunter2"), ("Serial Number: PX99123", "PX99"),
                   ("tool at http://localhost:3000/s/abcd/mcp", "abcd")):
    out = clean(text, "http://localhost:3000/s/abcd/mcp", "")
    assert gone not in out and "<" in out, (text, out)
# Kept: versions, slot addresses, times and numbers that look a little like addresses
for text in ("0000:42:00.0 at 23:59:30", "intel-opencl-icd: 25.18.33578.77-1146~24.04", "1.25.2.57.250224.65+i75-1", "INFO 127.0.0.1:8001", "libze1 1.24.0.0-1146", "qwen4-35b-a3b-ud-q4_k_m",
             "TLP Header: 60004010 4200ffff 00007ffe c87c3000", "RIP: 0010:intel_pch_type+0x15d/0x1e0 [i915]", "Adapter, adamant", "9,167 tokens", "2026-12-30 23:12:01"):
    assert clean(text) == text, clean(text)
assert str(report.ROOT) not in clean(f"{report.ROOT}/gguf/a.gguf")

# How it ended, and which lines count
assert "normally" in report.ended("Sending SIGTERM\nJournal stopped") and "without" in report.ended("GET /health")
for line in ("[Hardware Error]: event severity: fatal", "BUG: kernel NULL pointer dereference", "RIP: 0010:x [i915]", "i915 0000:42:00.0: [drm] *ERROR* GT0", "Out of memory: Killed process 5 (x)", "watchdog: BUG: soft lockup"):
    assert report.KERNEL.search(line), line
for line in ("Memory cgroup out of memory: Killed process 5 (x)", "x invoked oom-killer", "RIP: 0033:0x7a", "i915 0000:42:00.0: Using 47-bit DMA addresses", "usb 1-2: SerialNumber: 1"):
    assert not report.KERNEL.search(line), line
said = report.meaning(["2026-01-01 10:00:00 [Hardware Error]:   TLP Header: 60004010 4200ffff 00007ffe c87c3000", "2026-01-01 10:00:01 [Hardware Error]:   TLP Header: 00000001 0100000f 0 0", "x"])
assert len(said) == 2 and "write" in said[0] and "42:00.0" in said[0] and "poisoned" in said[0] and "read" in said[1] and "poisoned" not in said[1]

# The card log
LOG = """2026-01-01 10:00:00 card     0.0 GB used
2026-01-01 10:00:01 run      /usr/bin/python3 secret-plan.py --for someone
2026-01-01 10:00:02 opened   4242 /srv/x/llama-server -m private.gguf
2026-01-01 10:00:03 studio   access: login from 192.0.2.4
2026-01-01 10:00:04 studio   model: loaded qwen in 5s
2026-01-01 10:00:05 ended    exit -9: python3 secret-plan.py
2026-01-01 10:00:06 strange  something new
not a line"""
rows = report.card_log(LOG)
assert [r[20:].split(None, 1)[0] for r in rows] == ["card", "run", "opened", "studio", "ended"], rows
assert "secret" not in str(rows) and "private" not in str(rows) and "login" not in str(rows)
assert rows[1].endswith("python3") and rows[2].endswith("llama-server") and rows[4].endswith("exit -9 python3"), rows
assert len(report.card_log(LOG, "2026-01-01 10:00:02")) == 2 and len(report.card_log(LOG, most=1)) == 1

# A whole one, with made-up logs
report._run = lambda *cmd, **k: {"--list-boots": " -1 aaaa Thu 2026-01-01 08:00:00 CET Thu 2026-01-01 10:00:03 CET\n  0 bbbb Thu 2026-01-01 10:05:00 CET Thu 2026-01-01 11:00:00 CET"}.get(cmd[1], "") or \
    ("2026-01-01T09:59:00+01:00 tower kernel: BUG: bad thing in ```x```" if cmd[1:4] == ("-k", "-b", "-1") else "2026-01-01T10:06:00+01:00 tower python[1]: [error] loading x failed: y\n2026-01-01T09:06:00+01:00 tower python[1]: [error] older" if "-u" in cmd else "")
text = report.make(None, ["qwen"], [], ["zzzz-secret"])
assert "2026-01-01 08:00:00 to 2026-01-01 10:00:03: stopped without" in text and "BUG: bad thing" in text and "No Intel Max card" in text and "Loaded: qwen" in text
assert text.index("older") < text.index("loading x failed") and text.count("```") % 2 == 0
report._run = lambda *cmd, **k: ""
assert "cannot be read" in report.make(None, [], [{"at": 0, "kind": "error", "text": "boom"}, {"at": 0, "kind": "access", "text": "login"}]) and "login" not in report.make(None, [], [{"at": 0, "kind": "access", "text": "login"}])
print("all passed")
