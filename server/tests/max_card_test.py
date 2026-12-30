"""Checks the choice of card with made-up machines. Run: python server/tests/max_card_test.py"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as Device

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import max_card as mc                                             # noqa: E402

GB = 1024 ** 3
arc = Device(device_id=0x56A0, name="Intel(R) Arc(TM) A770 Graphics", uuid="8680a056-0800-0000-0300-000000000000", total_memory=16 * GB)
m1100 = Device(device_id=0x0BDA, name="Intel(R) Data Center GPU Max 1100", uuid="8680da0b-2f00-0000-4200-000000000000", total_memory=48 * GB)
second = Device(device_id=0x0BDA, name=m1100.name, uuid="8680da0b-2f00-0000-8a00-000000000000", total_memory=48 * GB)
half = Device(device_id=0x0BD5, name="Intel(R) Data Center GPU Max 1550", uuid="8680d50b-2f00-0000-4200-000000000001", total_memory=64 * GB)

assert mc.choose([m1100]) == 0 and mc.choose([arc, m1100]) == 1 and mc.choose([m1100, arc]) == 0
assert mc.choose([arc, m1100, second]) == 1 and mc.choose([half, half]) == 0 and mc.choose([arc]) == 0
assert mc.pci_address(m1100.uuid) == "0000:42:00.0" and mc.pci_address(second.uuid) == "0000:8a:00.0"
assert mc.pci_address("not a uuid") is None and mc.pci_address("de100000-0000-0000-0000-000000000000") is None
assert [mc.short_name(d.name) for d in (m1100, half, arc)] == ["Max 1100", "Max 1550", "Intel Max"]
assert mc.short_name("Intel(R) Graphics [0x0bda]") == "Intel Max"

order = [arc.uuid, m1100.uuid, second.uuid]
at = lambda i: order[i] if i < len(order) else ""                 # noqa: E731
assert mc.selector(m1100.uuid, at) == 1 and mc.selector(second.uuid, at) == 2 and mc.selector(half.uuid, at) is None

with tempfile.TemporaryDirectory() as tmp:
    cards = {}
    for n, pci in ((1, "0000:42:00.0"), (2, "0000:8a:00.0")):
        device = Path(tmp) / pci
        device.mkdir()
        card = cards[pci] = Path(tmp) / f"card{n}"
        card.mkdir()
        (card / "device").symlink_to(device)
        (card / "lmem_avail_bytes").write_text(str(100 * GB))
    found = []
    mc._find = lambda pci=None: found.append(pci) or cards.get(pci)
    mc.use(second)
    assert found == ["0000:8a:00.0"] and mc.CARD == cards["0000:8a:00.0"] and mc.NAME == "Max 1100"
    listing = ("| 0 | Device Name: Max |\n|   | PCI BDF Address: 0000:42:00.0 |\n"
               "| 1 | Device Name: Max |\n|   | PCI BDF Address: 0000:8a:00.0 |\n")
    assert mc.smi_id(listing) == "1" and mc.smi_id("") == "0"
    mc.use(half)
    assert mc.memory_free() == 64 * GB, "one half has 64 GB, whatever the driver says is free"
    (mc.CARD / "lmem_avail_bytes").write_text(str(20 * GB))
    assert mc.memory_free() == 20 * GB
    mc.CARD = None
    assert mc.memory_free() == 0 and mc.read(dict) is None and mc.smi_id(listing) == "0"
print("all passed")
