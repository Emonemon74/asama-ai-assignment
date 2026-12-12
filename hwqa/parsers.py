"""Pure functions: raw command/file text -> structured dicts.

Kept free of I/O so each one is unit-tested against captured output, and so the
LLM only ever sees normalised, already-computed numbers (it never does unit
maths itself, which is where small models hallucinate most).
"""

from __future__ import annotations

import json
import re
import shlex
from typing import Any

GIB = 1024 ** 3


def human_bytes(n: int | float | None, binary: bool = True) -> str | None:
    if n is None:
        return None
    base = 1024 if binary else 1000
    units = ["B", "KiB", "MiB", "GiB", "TiB"] if binary else ["B", "KB", "MB", "GB", "TB"]
    x = float(n)
    for u in units:
        if abs(x) < base or u == units[-1]:
            return f"{x:.0f} {u}" if u == "B" else f"{x:.1f} {u}"
        x /= base
    return None


def to_int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def parse_size_text(text: str) -> int | None:
    """'16 GB' / '16384 MB' / '64 GB' (dmidecode units are binary) -> bytes."""
    m = re.match(r"\s*([\d.]+)\s*(kB|KB|MB|GB|TB)", text or "")
    if not m:
        return None
    mult = {"kB": 1024, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3, "TB": 1024 ** 4}[m.group(2)]
    return int(float(m.group(1)) * mult)


# --- CPU ------------------------------------------------------------------------
def parse_lscpu_json(text: str) -> dict[str, str]:
    out: dict[str, str] = {}

    def walk(items):
        for it in items:
            key = (it.get("field") or "").rstrip(":").strip()
            if key and it.get("data") is not None:
                out.setdefault(key, str(it["data"]).strip())
            walk(it.get("children") or [])

    walk(json.loads(text).get("lscpu", []))
    return out


def parse_lscpu_text(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out.setdefault(k.strip(), v.strip())
    return out


def summarize_cpu(fields: dict[str, str]) -> dict[str, Any]:
    cpus = to_int(fields.get("CPU(s)"))
    tpc = to_int(fields.get("Thread(s) per core"))
    cps = to_int(fields.get("Core(s) per socket")) or to_int(fields.get("Core(s) per cluster"))
    sockets = to_int(fields.get("Socket(s)")) or 1
    cores = cps * sockets if cps else (cpus // tpc if cpus and tpc else None)
    flags = fields.get("Flags", "").split()
    return {
        "model": fields.get("Model name"),
        "vendor": fields.get("Vendor ID"),
        "architecture": fields.get("Architecture"),
        "physical_cores": cores,
        "logical_cpus": cpus,
        "threads_per_core": tpc,
        "sockets": sockets,
        "max_clock": _ghz(fields.get("CPU max MHz")),
        "min_clock": _ghz(fields.get("CPU min MHz")),
        "l2_cache": fields.get("L2 cache") or fields.get("L2"),
        "l3_cache": fields.get("L3 cache") or fields.get("L3"),
        "virtualization": fields.get("Virtualization"),
        "supports_avx2": "avx2" in flags if flags else None,
        "supports_avx512": any(f.startswith("avx512") for f in flags) if flags else None,
    }


def _ghz(mhz: str | None) -> str | None:
    try:
        return f"{float(mhz) / 1000:.2f} GHz"
    except (TypeError, ValueError):
        return None


def parse_proc_cpuinfo(text: str) -> dict[str, Any]:
    models = re.findall(r"^model name\s*:\s*(.+)$", text, flags=re.M)
    procs = re.findall(r"^processor\s*:", text, flags=re.M)
    return {"model": models[0].strip() if models else None, "logical_cpus": len(procs) or None}


# --- Memory -----------------------------------------------------------------------
def parse_free(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    lines = [l for l in text.splitlines() if l.strip()]
    header = lines[0].split()
    for line in lines[1:]:
        name, *vals = line.split()
        name = name.rstrip(":").lower()
        row = {h: to_int(v) for h, v in zip(header, vals)}
        out[name] = row
    mem, swap = out.get("mem", {}), out.get("swap", {})
    return {
        "total": human_bytes(mem.get("total")),
        "used": human_bytes(mem.get("used")),
        "available": human_bytes(mem.get("available")),
        "total_bytes": mem.get("total"),
        "available_bytes": mem.get("available"),
        "swap_total": human_bytes(swap.get("total")),
        "swap_used": human_bytes(swap.get("used")),
        "note": "Total is what the OS can use; it is slightly less than installed RAM "
                "because firmware/integrated graphics reserve some.",
    }


def parse_meminfo(text: str) -> dict[str, Any]:
    vals = {}
    for line in text.splitlines():
        m = re.match(r"(\w+):\s+(\d+)\s*kB", line)
        if m:
            vals[m.group(1)] = int(m.group(2)) * 1024
    return {
        "total": human_bytes(vals.get("MemTotal")),
        "available": human_bytes(vals.get("MemAvailable")),
        "total_bytes": vals.get("MemTotal"),
        "swap_total": human_bytes(vals.get("SwapTotal")),
    }


def _dmi_blocks(text: str, title: str) -> list[dict[str, str]]:
    blocks = []
    for chunk in re.split(r"\n(?=Handle 0x)", text):
        lines = chunk.splitlines()
        if len(lines) < 2 or lines[1].strip() != title:
            continue
        block = {}
        for line in lines[2:]:
            if ":" in line and line.startswith("\t") and not line.startswith("\t\t"):
                k, v = line.strip().split(":", 1)
                block[k.strip()] = v.strip()
        blocks.append(block)
    return blocks


def parse_dmidecode_memory(text: str) -> dict[str, Any]:
    arrays = _dmi_blocks(text, "Physical Memory Array")
    devices = _dmi_blocks(text, "Memory Device")
    max_cap = sum(filter(None, (parse_size_text(a.get("Maximum Capacity", "")) for a in arrays))) or None
    n_slots = sum(to_int(a.get("Number Of Devices")) or 0 for a in arrays) or len(devices)

    modules, empty = [], []
    for d in devices:
        size = parse_size_text(d.get("Size", ""))
        slot = d.get("Locator") or d.get("Bank Locator")
        if size is None:
            empty.append(slot)
            continue
        modules.append({
            "slot": slot,
            "size": human_bytes(size),
            "size_bytes": size,
            "type": d.get("Type"),
            "speed": d.get("Configured Memory Speed") or d.get("Speed"),
            "form_factor": d.get("Form Factor"),
            "manufacturer": d.get("Manufacturer"),
            "part_number": (d.get("Part Number") or "").strip() or None,
            "soldered": (d.get("Form Factor") or "").lower() == "row of chips",
        })

    installed = sum(m["size_bytes"] for m in modules)
    free_slots = len(empty)
    upgradable_slots = [m for m in modules if not m["soldered"]]
    result: dict[str, Any] = {
        "installed_total": human_bytes(installed),
        "slots_total": n_slots,
        "slots_used": len(modules),
        "slots_free": free_slots,
        "empty_slots": empty,
        "modules": modules,
        "max_supported_total": human_bytes(max_cap),
        "max_supported_bytes": max_cap,
        "memory_type": modules[0]["type"] if modules else None,
    }
    if max_cap:
        headroom = max(max_cap - installed, 0)
        result["headroom"] = human_bytes(headroom)
        if n_slots:
            per_slot = max_cap // n_slots
            result["max_per_slot_estimate"] = human_bytes(per_slot)
        if free_slots:
            # Largest stick that fits in a free slot without exceeding the board max.
            biggest = min(headroom, max_cap // n_slots if n_slots else headroom)
            result["largest_stick_for_free_slot"] = human_bytes(biggest)
            result["total_after_adding_largest_stick"] = human_bytes(installed + biggest)
        result["upgrade_summary"] = _upgrade_summary(result, upgradable_slots)
    if any(m["soldered"] for m in modules):
        result["soldered_note"] = "Some memory is soldered to the board ('Row Of Chips') and cannot be replaced."
    result["caveat"] = ("Maximum capacity comes from the firmware's DMI table, which is sometimes "
                        "conservative or outdated; check the laptop vendor's spec sheet before buying.")
    return result


def _upgrade_summary(r: dict, upgradable: list[dict]) -> str:
    if r["slots_free"]:
        return (f"{r['installed_total']} installed in {r['slots_used']} of {r['slots_total']} slots; "
                f"{r['slots_free']} slot(s) free. Board maximum {r['max_supported_total']}, so you can add "
                f"a module of up to {r.get('largest_stick_for_free_slot')}"
                f" ({r['memory_type'] or 'same type'}, matching speed), for {r.get('total_after_adding_largest_stick')} in total."
                + (f" Reaching the full {r['max_supported_total']} would mean replacing the existing module(s) too."
                   if r.get('total_after_adding_largest_stick') != r['max_supported_total'] else ""))
    if upgradable and r.get("headroom") and r["max_supported_bytes"] > sum(m["size_bytes"] for m in r["modules"]):
        return (f"All {r['slots_total']} slots are used ({r['installed_total']}). To reach the board maximum of "
                f"{r['max_supported_total']} you would replace existing module(s) with larger ones.")
    return f"Memory is at the board maximum of {r['max_supported_total']} or not user-replaceable."


# --- Storage ----------------------------------------------------------------------
def parse_lsblk(text: str) -> list[dict[str, Any]]:
    data = json.loads(text)
    disks = []
    for dev in data.get("blockdevices", []):
        if dev.get("type") != "disk" or (dev.get("name") or "").startswith(("loop", "zram", "ram")):
            continue
        size = to_int(dev.get("size"))
        name = dev.get("name", "")
        tran = (dev.get("tran") or "").lower() or None
        rota = dev.get("rota")
        rota = rota in (True, "1", 1)
        is_nvme = name.startswith("nvme") or tran == "nvme"
        kind = "NVMe SSD" if is_nvme else ("HDD (spinning)" if rota else "SSD (SATA/other)" if tran != "usb" else "USB drive")
        parts = []
        for ch in dev.get("children") or []:
            parts.append({"name": ch.get("name"), "size": human_bytes(to_int(ch.get("size")), binary=False),
                          "fstype": ch.get("fstype"), "mountpoint": ch.get("mountpoint")})
        disks.append({
            "name": name, "model": (dev.get("model") or "").strip() or None,
            "size": human_bytes(size, binary=False), "size_bytes": size,
            "kind": kind, "is_nvme": is_nvme, "rotational": rota, "transport": tran,
            "partitions": parts,
        })
    return disks


def parse_df(text: str) -> list[dict[str, Any]]:
    out = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 6:
            continue
        fs, total, used, avail, pct, mnt = parts[0], parts[1], parts[2], parts[3], parts[4], " ".join(parts[5:])
        out.append({"filesystem": fs, "mounted_on": mnt, "size": human_bytes(to_int(total), binary=False),
                    "used": human_bytes(to_int(used), binary=False),
                    "free": human_bytes(to_int(avail), binary=False), "use_percent": pct})
    return out


# --- PCI / GPU / USB ----------------------------------------------------------------
_ID = re.compile(r"\s*\[([0-9a-fA-F]{4})\]$")


def parse_lspci_mm(text: str) -> list[dict[str, Any]]:
    devs = []
    for line in text.splitlines():
        try:
            parts = shlex.split(line)
        except ValueError:
            continue
        if len(parts) < 4:
            continue
        positional = [p for p in parts[1:] if not p.startswith("-")]

        def clean(s):
            return _ID.sub("", s).strip()

        cls_raw = positional[0] if positional else ""
        cls_code = _ID.search(cls_raw)
        devs.append({
            "slot": parts[0],
            "class": clean(cls_raw),
            "class_code": cls_code.group(1) if cls_code else None,
            "vendor": clean(positional[1]) if len(positional) > 1 else None,
            "device": clean(positional[2]) if len(positional) > 2 else None,
        })
    return devs


def gpus_from_pci(devs: list[dict]) -> list[dict]:
    out = []
    for d in devs:
        if (d.get("class_code") or "").startswith("03") or re.search(r"VGA|3D|Display", d.get("class") or ""):
            vendor = d.get("vendor") or ""
            integrated = d.get("slot", "").startswith("00:") and any(v in vendor for v in ("Intel", "AMD", "Advanced Micro"))
            out.append({"vendor": vendor, "model": d.get("device"), "pci_slot": d.get("slot"),
                        "likely": "integrated" if integrated else "discrete"})
    return out


def parse_nvidia_smi(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) >= 3:
            out.append({"model": cols[0], "vram": cols[1], "driver": cols[2]})
    return out


def parse_lsusb(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        m = re.match(r"Bus (\d+) Device (\d+): ID ([0-9a-f]{4}):([0-9a-f]{4})\s*(.*)", line)
        if m and "root hub" not in m.group(5).lower():
            out.append({"bus": m.group(1), "id": f"{m.group(3)}:{m.group(4)}", "description": m.group(5).strip() or None})
    return out


def parse_os_release(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v.strip().strip('"')
    return out
