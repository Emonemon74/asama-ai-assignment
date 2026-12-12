"""The only code in HWQA that touches the operating system.

Safety model
------------
* The LLM never supplies a command. It picks a *tool name*; tools ask this module
  for one of the fixed COMMANDS below by key. No string from the model ever
  reaches argv or a file path.
* Binaries are resolved to absolute paths once, at startup, from a fixed list of
  system directories (not the user's $PATH), and executed with shell=False, so
  `;`, `&&`, `|`, `$()` have no meaning.
* Every command is read-only by construction (listing/inspection utilities with
  fixed flags), has a timeout, a minimal environment (LC_ALL=C for stable
  parsing), and capped output.
* Root: commands marked needs_root are only run through `sudo -n` (never prompts,
  never sees a password) and only when the user started HWQA with --allow-sudo.
  The recommended setup is a sudoers drop-in that allows exactly those binaries
  (see README). Without it the tools fall back to unprivileged sources.
* File reads are limited to an allow-list of /proc, /sys and /etc/os-release
  prefixes; paths are built by tools, never by the model.
"""

from __future__ import annotations

import glob as _glob
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

SAFE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
MAX_OUTPUT = 512 * 1024
TIMEOUT_S = 5


@dataclass(frozen=True)
class Command:
    binary: str
    args: tuple[str, ...]
    needs_root: bool = False


# Fixed, read-only command allow-list. Keys are what tools refer to.
COMMANDS: dict[str, Command] = {
    "lscpu_json": Command("lscpu", ("-J",)),
    "lscpu": Command("lscpu", ()),
    "free": Command("free", ("-b",)),
    "lsblk": Command("lsblk", ("-J", "-b", "-o", "NAME,SIZE,TYPE,MODEL,ROTA,TRAN,MOUNTPOINT,FSTYPE")),
    "lspci": Command("lspci", ("-mm", "-nn")),
    "lsusb": Command("lsusb", ()),
    "df": Command("df", ("-B1", "-x", "tmpfs", "-x", "devtmpfs", "-x", "squashfs", "-x", "overlay")),
    "nvidia_smi": Command("nvidia-smi", ("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")),
    "dmidecode_memory": Command("dmidecode", ("-t", "memory"), needs_root=True),
}

READ_PREFIXES = ("/proc/", "/sys/", "/etc/os-release")


@dataclass
class RunResult:
    ok: bool
    stdout: str = ""
    error: str = ""
    needs_root: bool = False


class Executor:
    """Runs allow-listed commands on the real machine."""

    def __init__(self, allow_sudo: bool = False):
        self.allow_sudo = allow_sudo
        self.binaries = {c.binary: shutil.which(c.binary, path=SAFE_PATH) for c in COMMANDS.values()}
        self.sudo = shutil.which("sudo", path=SAFE_PATH)
        self.is_root = hasattr(os, "geteuid") and os.geteuid() == 0

    # --- capability discovery -------------------------------------------------
    def available(self, key: str) -> bool:
        cmd = COMMANDS[key]
        if not self.binaries.get(cmd.binary):
            return False
        if cmd.needs_root and not (self.is_root or (self.allow_sudo and self.sudo)):
            return False
        return True

    def capabilities(self) -> dict[str, str]:
        out = {}
        for key, cmd in COMMANDS.items():
            if not self.binaries.get(cmd.binary):
                out[key] = "missing"
            elif cmd.needs_root and not self.is_root:
                out[key] = "sudo" if (self.allow_sudo and self.sudo) else "needs root (start with --allow-sudo)"
            else:
                out[key] = "ok"
        return out

    # --- execution --------------------------------------------------------------
    def run(self, key: str) -> RunResult:
        if key not in COMMANDS:  # defence in depth: tools only pass known keys
            return RunResult(False, error=f"command {key!r} is not allow-listed")
        cmd = COMMANDS[key]
        path = self.binaries.get(cmd.binary)
        if not path:
            return RunResult(False, error=f"{cmd.binary} is not installed")
        argv = [path, *cmd.args]
        if cmd.needs_root and not self.is_root:
            if not (self.allow_sudo and self.sudo):
                return RunResult(False, error=f"{cmd.binary} needs root", needs_root=True)
            argv = [self.sudo, "-n", *argv]  # -n: never prompt; fails fast if not permitted
        try:
            p = subprocess.run(argv, shell=False, capture_output=True, text=True,
                               timeout=TIMEOUT_S, env={"PATH": SAFE_PATH, "LC_ALL": "C"},
                               stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return RunResult(False, error=f"{cmd.binary} timed out after {TIMEOUT_S}s")
        except OSError as e:
            return RunResult(False, error=f"{cmd.binary} failed to start: {e}")
        if p.returncode != 0:
            err = (p.stderr or "").strip()[:300]
            needs_root = cmd.needs_root or "permission denied" in err.lower()
            return RunResult(False, error=f"{cmd.binary} exited {p.returncode}: {err}", needs_root=needs_root)
        return RunResult(True, stdout=p.stdout[:MAX_OUTPUT])

    def read(self, path: str) -> str | None:
        if not _allowed_path(path):
            return None
        try:
            return Path(path).read_text(errors="replace")[:MAX_OUTPUT].strip()
        except OSError:
            return None

    def glob(self, pattern: str) -> list[str]:
        if not _allowed_path(pattern):
            return []
        return sorted(_glob.glob(pattern))


def _allowed_path(path: str) -> bool:
    norm = os.path.normpath(path)
    return ".." not in path and any(norm == p.rstrip("/") or norm.startswith(p) for p in READ_PREFIXES)


class FixtureExecutor(Executor):
    """Replays captured command output from a directory, for tests and for
    developing on a non-Linux machine. Layout:
        <dir>/commands/<key>.txt   stdout of COMMANDS[key]
        <dir>/files/<abs path>     contents of a /proc or /sys file
    A missing commands/<key>.txt means "binary not installed".
    """

    def __init__(self, root: str | Path, allow_sudo: bool = False, is_root: bool = False):
        self.root = Path(root)
        self.allow_sudo = allow_sudo
        self.is_root = is_root
        self.sudo = "/usr/bin/sudo"
        present = {p.stem for p in (self.root / "commands").glob("*.txt")}
        self.binaries = {}
        for key, cmd in COMMANDS.items():
            if key in present:
                self.binaries[cmd.binary] = f"/usr/bin/{cmd.binary}"
            else:
                self.binaries.setdefault(cmd.binary, None)

    def run(self, key: str) -> RunResult:
        if key not in COMMANDS:
            return RunResult(False, error=f"command {key!r} is not allow-listed")
        cmd = COMMANDS[key]
        f = self.root / "commands" / f"{key}.txt"
        if not f.exists():
            return RunResult(False, error=f"{cmd.binary} is not installed")
        if cmd.needs_root and not (self.is_root or self.allow_sudo):
            return RunResult(False, error=f"{cmd.binary} needs root", needs_root=True)
        return RunResult(True, stdout=f.read_text())

    def read(self, path: str) -> str | None:
        if not _allowed_path(path):
            return None
        f = self.root / "files" / path.lstrip("/")
        return f.read_text().strip() if f.is_file() else None

    def glob(self, pattern: str) -> list[str]:
        if not _allowed_path(pattern):
            return []
        base = self.root / "files"
        return sorted("/" + str(p.relative_to(base)) for p in base.glob(pattern.lstrip("/")))
