"""
What the start of a GGUF file says: its facts and the number formats of its weights. Some makers use formats of their
own, which only their changed version of llama.cpp can read. They fail when the model loads, so Studio looks before
the download and before loading.
"""

import re
import struct
from pathlib import Path

HEADER = Path(__file__).resolve().parent.parent / "llama.cpp/ggml/include/ggml.h"
MOST = 200 * 1024 ** 2              # bytes read of a file on Hugging Face before giving up. The vocabulary takes about 10 MB
SIZES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# A format in a file name. The letters before Q tell apart what the engine knows (Q, IQ, TQ) from makers' own.
IN_NAME = re.compile(r"(?:^|[-._])([A-Z]{0,4}Q\d(?:_[A-Z0-9]+)*)(?=$|[-.])", re.I)


def formats() -> dict[int, str]:
    """{number: name} of the formats the engine knows, from its own source. Empty if that is gone."""
    try:
        found = re.findall(r"^\s*GGML_TYPE_(\w+)\s*=\s*(\d+),", HEADER.read_text(), re.M)
    except OSError:
        return {}
    return {int(n): name for name, n in found if name != "COUNT"}


def read(f) -> tuple[dict, set[int]]:
    """(facts, numbers of the formats used). `f` needs only read(n)."""
    def take(n):
        data = f.read(n)
        if len(data) != n:
            raise ValueError("the file ends too early")
        return data

    def skip(n):
        if hasattr(f, "seek"):
            f.seek(n, 1)
        else:
            while n:
                n -= len(take(min(n, 1 << 20)))

    def num(fmt):
        return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

    def text():
        return take(num("Q")).decode("utf-8", "replace")

    def value(kind):
        if kind == 8:
            return text()
        if kind == 9:
            inner, count = num("I"), num("Q")
            if inner in SIZES:
                skip(count * struct.calcsize("<" + SIZES[inner]))
            elif inner == 8:
                for _ in range(count):
                    skip(num("Q"))
            else:
                for _ in range(count):
                    value(inner)
            return None
        return num(SIZES[kind])

    if take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    num("I")
    tensors, facts = num("Q"), num("Q")
    meta, used = {text(): value(num("I")) for _ in range(facts)}, set()
    for _ in range(tensors):
        text()
        skip(8 * num("I"))
        used.add(num("I"))
        num("Q")
    return meta, used


class _Stream:
    def __init__(self, response):
        self.pieces, self.have, self.total = response.iter_content(1 << 18), b"", 0

    def read(self, n: int) -> bytes:
        while len(self.have) < n:
            piece = next(self.pieces, None)
            if piece is None:
                break
            self.total += len(piece)
            if self.total > MOST:
                raise ValueError("the start of the file is too long")
            self.have += piece
        out, self.have = self.have[:n], self.have[n:]
        return out


def remote(url: str, headers: dict) -> set[int]:
    """The formats in a file on the internet. Reads only its start."""
    import requests
    with requests.get(url, headers={**headers, "Accept-Encoding": "identity"}, stream=True, timeout=15) as r:
        r.raise_for_status()
        return read(_Stream(r))[1]


def unknown(used: set[int]) -> list[int]:
    known = formats()
    return sorted(n for n in used if n not in known) if known else []


def odd_name(file: str) -> str | None:
    """The format in this file's name, if the engine does not know that kind."""
    known = {name.upper() for name in formats().values()}
    for name in IN_NAME.findall(Path(file).stem) if known else ():
        letters = name.upper().split("Q")[0]
        if letters not in ("", "I", "T") and name.upper() not in known or re.fullmatch(r"Q4_0_\d_\d", name, re.I):
            return name
    return None


def problem(file: str, numbers: list[int] = ()) -> str:
    """For the user. Numbers without a name are all there is to say about formats that are not in the name."""
    name = odd_name(file) or (f"number {', '.join(map(str, numbers))}" if numbers else "")
    return f"Uses the number format {name}, which Studio's engine cannot read"
