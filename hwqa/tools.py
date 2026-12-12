"""High-level hardware tools exposed to the LLM.

Each tool:
  * takes no free-form arguments (nothing the model writes reaches the OS),
  * tries the best source first and falls back to unprivileged ones,
  * returns {"data": ..., "sources": [...], "missing": [...]} so the model can
    say *what* it could not determine and why, instead of guessing.

Capability discovery: a tool is only offered to the model if at least one of
its sources exists on this machine (see ToolRegistry.available_tools).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from . import parsers as P
from .executor import Executor


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[[Executor], dict]
    sources: tuple[str, ...]  # command keys or file paths; used for discovery


def _result(data: Any, sources: list[str], missing: list[str] | None = None) -> dict:
    return {"data": data, "sources": sources, "missing": missing or []}


# --- tool implementations ----------------------------------------------------------
def system_overview(ex: Executor) -> dict:
    srcs, data = [], {}
    osr = ex.read("/etc/os-release")
    if osr:
        o = P.parse_os_release(osr)
        data["os"] = o.get("PRETTY_NAME") or o.get("NAME")
        srcs.append("/etc/os-release")
    kernel = ex.read("/proc/sys/kernel/osrelease")
    if kernel:
        data["kernel"] = kernel
        srcs.append("/proc/sys/kernel/osrelease")
    dmi = {}
    for f in ("sys_vendor", "product_name", "product_version", "board_vendor", "board_name",
              "bios_vendor", "bios_version", "bios_date", "chassis_type"):
        v = ex.read(f"/sys/class/dmi/id/{f}")
        if v:
            dmi[f] = v
    if dmi:
        srcs.append("/sys/class/dmi/id/*")
        data.update({"manufacturer": dmi.get("sys_vendor"), "model": dmi.get("product_name"),
                     "model_version": dmi.get("product_version"),
                     "motherboard": " ".join(filter(None, [dmi.get("board_vendor"), dmi.get("board_name")])) or None,
                     "bios": " ".join(filter(None, [dmi.get("bios_vendor"), dmi.get("bios_version"), dmi.get("bios_date")])) or None})
    missing = [] if dmi else ["manufacturer/model (no /sys/class/dmi; virtual machine or container?)"]
    return _result(data, srcs, missing)


def cpu_info(ex: Executor) -> dict:
    r = ex.run("lscpu_json")
    if r.ok:
        try:
            return _result(P.summarize_cpu(P.parse_lscpu_json(r.stdout)), ["lscpu -J"])
        except (ValueError, KeyError):
            pass
    r = ex.run("lscpu")
    if r.ok:
        return _result(P.summarize_cpu(P.parse_lscpu_text(r.stdout)), ["lscpu"])
    txt = ex.read("/proc/cpuinfo")
    if txt:
        return _result(P.parse_proc_cpuinfo(txt), ["/proc/cpuinfo"], ["core count/caches (lscpu not installed)"])
    return _result(None, [], ["CPU details: no lscpu and /proc/cpuinfo unreadable"])


def memory_usage(ex: Executor) -> dict:
    r = ex.run("free")
    if r.ok:
        return _result(P.parse_free(r.stdout), ["free -b"])
    txt = ex.read("/proc/meminfo")
    if txt:
        return _result(P.parse_meminfo(txt), ["/proc/meminfo"])
    return _result(None, [], ["memory usage"])


def memory_slots(ex: Executor) -> dict:
    r = ex.run("dmidecode_memory")
    if r.ok:
        return _result(P.parse_dmidecode_memory(r.stdout), ["dmidecode -t memory"])
    # Unprivileged fallback: we know the total but not slots/max capacity.
    usage = memory_usage(ex)["data"] or {}
    why = ("needs root: restart with `hwqa --allow-sudo` after adding the sudoers rule in the README"
           if r.needs_root else r.error)
    return _result({"total_visible_to_os": usage.get("total")},
                   ["free -b"] if usage else [],
                   [f"slot layout, module sizes and board maximum ({why})"])


def storage(ex: Executor) -> dict:
    r = ex.run("lsblk")
    if r.ok:
        return _result(P.parse_lsblk(r.stdout), ["lsblk -J"])
    disks = []
    for path in ex.glob("/sys/block/*"):
        name = path.rsplit("/", 1)[-1]
        if name.startswith(("loop", "ram", "zram")):
            continue
        sectors = P.to_int(ex.read(f"{path}/size"))
        rota = ex.read(f"{path}/queue/rotational")
        disks.append({"name": name, "size": P.human_bytes(sectors * 512 if sectors else None, binary=False),
                      "is_nvme": name.startswith("nvme"), "rotational": rota == "1"})
    if disks:
        return _result(disks, ["/sys/block/*"], ["disk model names (lsblk not installed)"])
    return _result(None, [], ["storage devices"])


def disk_usage(ex: Executor) -> dict:
    r = ex.run("df")
    return _result(P.parse_df(r.stdout), ["df -B1"]) if r.ok else _result(None, [], [f"disk usage ({r.error})"])


def gpu_info(ex: Executor) -> dict:
    srcs, missing = [], []
    gpus: list[dict] = []
    r = ex.run("lspci")
    if r.ok:
        gpus = P.gpus_from_pci(P.parse_lspci_mm(r.stdout))
        srcs.append("lspci -mm -nn")
    else:
        missing.append(f"PCI device list ({r.error})")
    n = ex.run("nvidia_smi")
    if n.ok:
        srcs.append("nvidia-smi")
        details = P.parse_nvidia_smi(n.stdout)
        for g in gpus:
            if "NVIDIA" in (g.get("vendor") or "") and details:
                g.update({"vram": details[0]["vram"], "driver": details[0]["driver"]})
        if not gpus:
            gpus = details
    elif any("NVIDIA" in (g.get("vendor") or "") for g in gpus):
        missing.append("NVIDIA VRAM/driver (nvidia-smi not installed)")
    drm = ex.glob("/sys/class/drm/card[0-9]")
    if drm:
        srcs.append("/sys/class/drm")
    return _result({"gpus": gpus, "drm_cards": [d.rsplit('/', 1)[-1] for d in drm]}, srcs, missing)


def battery(ex: Executor) -> dict:
    bats = []
    for path in ex.glob("/sys/class/power_supply/BAT*"):
        f = lambda k: ex.read(f"{path}/{k}")  # noqa: E731
        full = P.to_int(f("energy_full")) or P.to_int(f("charge_full"))
        design = P.to_int(f("energy_full_design")) or P.to_int(f("charge_full_design"))
        bats.append({
            "name": path.rsplit("/", 1)[-1], "status": f("status"),
            "charge_percent": P.to_int(f("capacity")),
            "health_percent": round(100 * full / design, 1) if full and design else None,
            "cycle_count": P.to_int(f("cycle_count")),
            "technology": f("technology"), "manufacturer": f("manufacturer"), "model": f("model_name"),
        })
    if not bats:
        return _result(None, ["/sys/class/power_supply"], ["battery (none found: desktop, VM or container)"])
    return _result(bats, ["/sys/class/power_supply/BAT*"])


def network_adapters(ex: Executor) -> dict:
    srcs, adapters = [], []
    for path in ex.glob("/sys/class/net/*"):
        name = path.rsplit("/", 1)[-1]
        if name == "lo":
            continue
        wireless = bool(ex.glob(f"{path}/wireless")) or name.startswith("wl")
        adapters.append({"interface": name, "type": "wifi" if wireless else "ethernet/virtual",
                         "state": ex.read(f"{path}/operstate"),
                         "speed_mbps": P.to_int(ex.read(f"{path}/speed"))})
    if adapters:
        srcs.append("/sys/class/net")
    chips = []
    r = ex.run("lspci")
    if r.ok:
        chips = [{"vendor": d["vendor"], "model": d["device"]} for d in P.parse_lspci_mm(r.stdout)
                 if (d.get("class_code") or "").startswith("02")]
        srcs.append("lspci -mm -nn")
    return _result({"interfaces": adapters, "controllers": chips}, srcs)


def usb_devices(ex: Executor) -> dict:
    r = ex.run("lsusb")
    return _result(P.parse_lsusb(r.stdout), ["lsusb"]) if r.ok else _result(None, [], [f"USB devices ({r.error})"])


def temperatures(ex: Executor) -> dict:
    out = []
    for path in ex.glob("/sys/class/thermal/thermal_zone*"):
        t = P.to_int(ex.read(f"{path}/temp"))
        if t is not None:
            out.append({"zone": ex.read(f"{path}/type"), "celsius": round(t / 1000, 1)})
    if not out:
        return _result(None, [], ["temperature sensors (no thermal zones exposed)"])
    return _result(out, ["/sys/class/thermal/*"])


TOOLS: list[Tool] = [
    Tool("get_system_overview", "Laptop manufacturer and model, motherboard, BIOS version, Linux distribution and kernel.",
         system_overview, ("/etc/os-release", "/proc/sys/kernel/osrelease")),
    Tool("get_cpu_info", "Processor model, physical cores, threads, clock speeds, caches, virtualization and AVX support.",
         cpu_info, ("lscpu_json", "lscpu", "/proc/cpuinfo")),
    Tool("get_memory_usage", "Total RAM visible to the OS, used and available RAM, and swap.",
         memory_usage, ("free", "/proc/meminfo")),
    Tool("get_memory_slots", "Physical RAM layout: installed modules, slot count, used/free slots, RAM type and speed, "
         "board maximum capacity and an upgrade summary. Use for any 'can I upgrade/add RAM' question.",
         memory_slots, ("dmidecode_memory", "free")),
    Tool("get_storage_devices", "Physical disks: model, size, NVMe vs SATA SSD vs HDD, partitions.",
         storage, ("lsblk", "/sys/block")),
    Tool("get_disk_usage", "Free and used space on each mounted filesystem.", disk_usage, ("df",)),
    Tool("get_gpu_info", "Graphics cards: integrated/discrete, vendor, model, VRAM and driver if available.",
         gpu_info, ("lspci", "nvidia_smi", "/sys/class/drm")),
    Tool("get_battery_info", "Battery charge, health (capacity vs design) and cycle count.",
         battery, ("/sys/class/power_supply",)),
    Tool("get_network_adapters", "Wi-Fi and Ethernet interfaces, link state and network controller chips.",
         network_adapters, ("/sys/class/net", "lspci")),
    Tool("get_usb_devices", "Connected USB devices.", usb_devices, ("lsusb",)),
    Tool("get_temperatures", "Current temperature sensor readings (CPU/ACPI zones).",
         temperatures, ("/sys/class/thermal",)),
]


class ToolRegistry:
    """Discovers which tools work here, runs them, and caches results per session."""

    def __init__(self, executor: Executor, cache_ttl: float = 60.0):
        self.ex = executor
        self.cache_ttl = cache_ttl
        self._cache: dict[str, tuple[float, dict]] = {}
        self.tools = {t.name: t for t in TOOLS if self._has_source(t)}

    def _has_source(self, t: Tool) -> bool:
        for s in t.sources:
            if s.startswith("/"):
                if self.ex.read(s) is not None or self.ex.glob(s.rstrip("/") + "/*") or self.ex.glob(s):
                    return True
            elif self.ex.binaries.get(_binary(s)):
                return True
        return False

    def schemas(self) -> list[dict]:
        return [{"type": "function", "function": {
            "name": t.name, "description": t.description,
            "parameters": {"type": "object", "properties": {}, "required": []}}}
            for t in self.tools.values()]

    def call(self, name: str) -> dict:
        if name not in self.tools:
            return {"error": f"unknown or unavailable tool {name!r}",
                    "available_tools": sorted(self.tools)}
        hit = self._cache.get(name)
        if hit and time.monotonic() - hit[0] < self.cache_ttl:
            return {**hit[1], "cached": True}
        res = self.tools[name].fn(self.ex)
        self._cache[name] = (time.monotonic(), res)
        return res


def _binary(key: str) -> str:
    from .executor import COMMANDS
    return COMMANDS[key].binary if key in COMMANDS else key
