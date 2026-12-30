"""Turns a file attached to a chat into text for the model. Nothing is kept."""

import io
import subprocess
import tempfile
import zipfile
from pathlib import PurePath
from xml.etree import ElementTree

LARGEST = 50 * 1024 ** 2            # bytes of the file
MOST_TEXT = 8_000_000               # characters, about two million tokens
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class Unreadable(Exception):
    """The message is shown to the user."""


def text_of(name: str, data: bytes) -> str:
    if len(data) > LARGEST:
        raise Unreadable(f"{name} is larger than {LARGEST // 1024 ** 2} MB")
    kind = PurePath(name.lower()).suffix
    if data.startswith(b"%PDF"):
        text = _pdf(name, data)
    elif kind == ".docx":
        text = _docx(name, data)
    else:
        text = _plain(name, data)
    text = text.replace("\r\n", "\n").replace("\x00", "").strip(" \t\r\n")       # form feeds stay: they count the pages of a PDF
    if not text.strip():
        raise Unreadable(f"{name} has no text in it")
    if len(text) > MOST_TEXT:
        raise Unreadable(f"{name} has {len(text):,} characters of text, more than any model here can read")
    return text


def _plain(name: str, data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", "replace")
    if b"\x00" in data[:100_000]:
        raise Unreadable(f"{name} is not a text file. Text, code, PDF and Word (.docx) files work")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def _pdf(name: str, data: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(data)
        f.flush()
        try:
            r = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", f.name, "-"],
                               capture_output=True, timeout=120)
        except FileNotFoundError:
            raise Unreadable("Reading PDF files needs one more program: sudo apt install poppler-utils") from None
        except subprocess.TimeoutExpired:
            raise Unreadable(f"{name} took too long to read") from None
    if r.returncode:
        why = "it is locked with a password" if b"password" in r.stderr.lower() else "the file is damaged"
        raise Unreadable(f"{name} could not be read: {why}")
    text = r.stdout.decode("utf-8", "replace")
    if not text.strip():
        raise Unreadable(f"{name} holds only pictures of text, for example a scan. It would need text recognition first")
    return text


def _docx(name: str, data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if z.getinfo("word/document.xml").file_size > 4 * LARGEST:
                raise Unreadable(f"{name} is too large")
            raw = z.read("word/document.xml")
        if b"<!DOCTYPE" in raw[:2000]:
            raise ValueError("unexpected document type")
        root = ElementTree.fromstring(raw)
    except (zipfile.BadZipFile, KeyError, ValueError, ElementTree.ParseError):
        raise Unreadable(f"{name} could not be read: the file is damaged") from None
    lines = []
    for p in root.iter(W + "p"):
        lines.append("".join(t.text or "" if t.tag == W + "t" else "\t" if t.tag == W + "tab" else "\n"
                             for t in p.iter() if t.tag in (W + "t", W + "tab", W + "br")))
    return "\n".join(lines)
