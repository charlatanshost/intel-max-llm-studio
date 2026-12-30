"""
Pictures in a chat, checked before the engine sees them.

The engine can also fetch a picture from a web address. That is never passed on, because anyone
who can chat could then make this computer open addresses inside its own network.
"""

import base64
import binascii
import re
import struct
import zlib

LARGEST = 20 * 1024 ** 2            # bytes of one picture
MOST_PIXELS = 40_000_000            # unpacked, a picture takes at least 3 bytes for each
MOST = 50                           # pictures in one request
DATA = re.compile(r"data:image/[\w.+-]+;base64,", re.I)


class Unusable(Exception):
    """The message is shown to the user."""


def _jpeg_size(data: bytes) -> tuple[int, int]:
    at = 2
    while at + 9 <= len(data):
        if data[at] != 0xFF:
            break
        kind = data[at + 1]
        if kind == 0xFF:
            at += 1
        elif kind == 0x01 or 0xD0 <= kind <= 0xD8:
            at += 2
        elif 0xC0 <= kind <= 0xCF and kind not in (0xC4, 0xC8, 0xCC):
            height, width = struct.unpack(">HH", data[at + 5:at + 9])
            return width, height
        else:
            at += 2 + struct.unpack(">H", data[at + 2:at + 4])[0]
    return 0, 0


def size_of(data: bytes) -> tuple[int, int]:
    """(width, height) from the header, or (0, 0) for anything but PNG and JPEG."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR" and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    if data.startswith(b"\xff\xd8"):
        return _jpeg_size(data)
    return 0, 0


def plain_png(width: int, height: int) -> str:
    """A gray picture as a data URL, for warming up."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\0" + b"\x80" * width) * height)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(data).decode()


def part(p: dict) -> dict:
    """An image_url part of a message, with nothing in it but a picture that can be used."""
    inner = p.get("image_url")
    url = inner.get("url") if isinstance(inner, dict) else inner
    if not isinstance(url, str) or not (head := DATA.match(url)):
        raise Unusable("Pictures must be in the message itself (data:image/...;base64), not a web address")
    if len(url) > LARGEST * 4 // 3 + 200:
        raise Unusable(f"A picture is larger than {LARGEST // 1024 ** 2} MB")
    try:
        data = base64.b64decode(url[head.end():], validate=True)
    except (binascii.Error, ValueError):
        raise Unusable("A picture is damaged") from None
    width, height = size_of(data)
    if not width or not height:
        raise Unusable("Only PNG and JPEG pictures can be used")
    if width * height > MOST_PIXELS:
        raise Unusable(f"A picture has {width} x {height} pixels, which is too many")
    return {"type": "image_url", "image_url": {"url": url}}
