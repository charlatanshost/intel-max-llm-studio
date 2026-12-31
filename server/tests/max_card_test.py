"""Checks the choice of card with made-up machines. Run: python server/tests/max_card_test.py"""
import os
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

# Health
fine = {"errors": {}, "bus_errors": {"correctable": 0, "nonfatal": 0, "fatal": 0}, "temp_core": 40.0, "temp_memory": 38.0, "throttled": []}


def look(**change):
    h = mc.health({**fine, **change})
    return h["state"], " | ".join(c["text"] for c in h["checks"] if c["state"] == h["state"])


assert look()[0] == "ok" and all(c["state"] == "ok" for c in mc.health(fine)["checks"])
state, text = look(errors={"hbm_uncorrectable_stack0_channel1_psch0": 2})
assert state == "bad" and "memory" in text and "(2)" in text
state, text = look(errors={"hbm_correctable_stack0_channel1_psch0": 7, "correctable_slm": 1, "gsc_correctable_sram_ecc": 1})
assert state == "watch" and "corrected itself" in text and "chip" in text and "not be corrected" not in text
assert look(errors={"soc_fatal_pciaer": 1})[0] == look(errors={"fatal_guc": 1})[0] == look(errors={"gsc_nonfatal_sram_ecc": 1})[0] == "bad"
state, text = look(errors={"engine_reset": 3})
assert state == "watch" and "driver had trouble" in text
assert "and 2 more kinds" in look(errors={f"fatal_{i}": 1 for i in range(6)})[1]
assert look(errors=None)[0] == "unknown" and look(errors=None, temp_core=120.0)[0] == "bad"
assert look(bus_errors=None)[0] == "ok" and look(bus_errors={**fine["bus_errors"], "fatal": 1})[0] == "bad"
assert look(bus_errors={**fine["bus_errors"], "correctable": 12})[0] == "watch"
assert look(temp_memory=85.0)[0] == "bad" and look(temp_memory=81.0)[0] == "watch" and look(temp_core=99.0)[0] == "ok"
assert look(temp_core=None, temp_memory=None)[0] == "ok"
assert "Reading" in str(mc.health({**fine, "temp_core": None, "temp_memory": None, "temp_asked": False}))
assert look(throttled=["pl4"])[0] == "ok" and look(throttled=["pl1", "thermal"])[0] == "watch"

# Programs, and errors of the slot connection
with tempfile.TemporaryDirectory() as tmp:
    slot = Path(tmp) / "bridge" / "gpu"
    slot.mkdir(parents=True)
    mc.CARD = Path(tmp) / "card0"
    mc.CARD.mkdir()
    (mc.CARD / "device").symlink_to(slot)
    assert mc._bus_errors() is None and mc.programs() is None
    for folder, n in ((slot, 1), (slot.parent, 2)):
        (folder / "aer_dev_correctable").write_text(f"RxErr 0\nBadTLP {n}\nTOTAL_ERR_COR {n}\n")
        (folder / "aer_dev_fatal").write_text("Undefined 0\nTOTAL_ERR_FATAL 0\n")
    assert mc._bus_errors() == {"correctable": 3, "nonfatal": 0, "fatal": 0}
    for n, (pid, name, there, made) in enumerate(((os.getpid(), "python", 5, 9), (os.getpid(), "python", 7, 9), (1, "<other>", 100, 100), ("<999999999>", "gone", None, 3), ("", "", 1, 1))):
        sizes = mc.CARD / f"clients/{n}/total_device_memory_buffer_objects"
        sizes.mkdir(parents=True)
        (sizes.parent / "pid").write_text(f"{pid}\n")
        (sizes.parent / "name").write_text(f"{name}\n")
        (sizes / "created_bytes").write_text(str(made))
        if there is not None:
            (sizes / "prelim_resident_created_bytes").write_text(str(there))
    rows = mc.programs(os.getppid())
    assert [(r["name"], r["memory"], r["ours"]) for r in rows] == [("other", 100, False), ("python", 12, True), ("gone", 3, False)], rows
    assert rows[0]["user"] == "root" and rows[2]["user"] is None and not any(r["ours"] for r in mc.programs())
print("all passed")
