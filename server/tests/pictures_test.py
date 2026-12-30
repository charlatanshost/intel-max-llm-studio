"""Pictures in requests, and the files of models that can see. Run: python server/tests/pictures_test.py"""
import base64, struct, sys, tempfile, zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catalog
import gguf_engine as g
import pictures as p


def png(w, h):
    chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"\0")) + chunk(b"IEND", b"")


def part(data, kind="image/png"):
    return {"type": "image_url", "image_url": {"url": f"data:{kind};base64," + (data if isinstance(data, str) else base64.b64encode(data).decode())}}


def refused(x):
    try:
        p.part(x)
    except p.Unusable as e:
        return str(e)
    raise AssertionError(f"{x!r:.90} should be refused")


jpeg = b"\xff\xd8\xff\xe0\x00\x04ab\xff\xff\xc2\x00\x11\x08" + struct.pack(">HH", 480, 640) + bytes(12)
assert p.size_of(png(30, 20)) == (30, 20) and p.size_of(jpeg) == (640, 480)
assert p.size_of(base64.b64decode(p.plain_png(64, 48).split(",")[1])) == (64, 48) and p.part({"type": "image_url", "image_url": p.plain_png(64, 48)})
good = part(png(30, 20)); assert p.part({**good, "extra": 1}) == good and p.part({"type": "image_url", "image_url": good["image_url"]["url"]}) == good
for url in ("http://192.0.2.1/x.png", "https://example.com/a.png", "file:///etc/passwd", "iVBORw0KGgo=", "data:text/html;base64,AAAA", "data:video/mp4;base64,AAAA", "", None, 5):
    assert "not a web address" in refused({"type": "image_url", "image_url": {"url": url}}), url
assert "not a web address" in refused({"type": "image_url"})
assert "damaged" in refused(part("AA*A")) and "damaged" in refused(part("AAAA,http://x"))
for data in (b"", b"GIF89a" + bytes(30), b"RIFF0000WEBP", b"\xff\xd8", b"\xff\xd8\xff\xe0\xff\xff", b"\x89PNG\r\n\x1a\n", png(0, 5), b"<svg/>"):
    assert "Only PNG and JPEG" in refused(part(data)), data
assert "too many" in refused(part(png(60000, 60000))) and "larger than" in refused(part("A" * (p.LARGEST * 4 // 3 + 400)))

# One vision part serves every version of a model, and no other model.
g.GGUF_DIR = Path(tempfile.mkdtemp()); (g.GGUF_DIR / "vision").mkdir()
see = g.GGUF_DIR / "vision/Qwen4-35B-A3B.gguf"; see.touch()
for n in ("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "Qwen4-35B-A3B-Q8_0.gguf", "Qwen4-35B-A3B-BF16.gguf", "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"):
    assert g.vision_file(n) == see and g.vision(Path(n)) == see, n
for n in ("Qwen4-35B-A3B-Coder-Q4_K_M.gguf", "Qwen4-35B-Q4_K_M.gguf", "Qwen3-8B-Q4_K_M.gguf"):
    assert g.vision(Path(n)) is None, n

v = catalog.vision_part
assert v([("a-Q4_K_M.gguf", 9), ("mmproj-BF16.gguf", 3), ("mmproj-F16.gguf", 2), ("mmproj-F32.gguf", 4)]) == {"file": "mmproj-F16.gguf", "size": 2}
assert v([("mmproj-X-Q8_0.gguf", 1), ("mmproj-X-BF16.gguf", 2)])["file"] == "mmproj-X-BF16.gguf" and v([("Old/mmproj-F16.gguf", 1), ("mmproj-F16.gguf_file", 1), ("a.gguf", 1)]) is None
assert [x["label"] for x in catalog.versions([("a-Q4_K_M.gguf", 9), ("mmproj-F16.gguf", 2)])] == ["Q4_K_M"]
print("all passed")
