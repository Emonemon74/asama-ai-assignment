from pathlib import Path

import pytest

from common.llm import ChatResult, ToolCall
from hwqa import parsers as P
from hwqa.agent import HardwareAgent
from hwqa.executor import COMMANDS, Executor, FixtureExecutor, _allowed_path
from hwqa.tools import ToolRegistry

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "thinkpad-e14"


def reg(allow_sudo=True, root=FIX):
    return ToolRegistry(FixtureExecutor(root, allow_sudo=allow_sudo))


# --- parsers -----------------------------------------------------------------------
def test_memory_upgrade_matches_spec_example():
    d = reg().call("get_memory_slots")["data"]
    assert (d["installed_total"], d["slots_used"], d["slots_total"]) == ("16.0 GiB", 1, 2)
    assert d["max_supported_total"] == "64.0 GiB"
    assert d["largest_stick_for_free_slot"] == "32.0 GiB"
    assert d["total_after_adding_largest_stick"] == "48.0 GiB"
    assert "replacing the existing module" in d["upgrade_summary"]


def test_soldered_memory_is_flagged():
    text = (FIX / "commands" / "dmidecode_memory.txt").read_text().replace("Form Factor: SODIMM", "Form Factor: Row Of Chips")
    d = P.parse_dmidecode_memory(text)
    assert d["modules"][0]["soldered"] and "soldered_note" in d


def test_storage_detects_nvme_and_skips_loop():
    disks = reg().call("get_storage_devices")["data"]
    assert [d["name"] for d in disks] == ["nvme0n1"]
    assert disks[0]["kind"] == "NVMe SSD"


def test_lspci_gpu_and_battery_health():
    gpus = reg().call("get_gpu_info")["data"]["gpus"]
    assert gpus[0]["vendor"] == "Intel Corporation" and "Iris Xe" in gpus[0]["model"]
    bat = reg().call("get_battery_info")["data"][0]
    assert bat["health_percent"] == 87.8 and bat["cycle_count"] == 312


def test_cpu_from_lscpu_json():
    cpu = reg().call("get_cpu_info")["data"]
    assert cpu["physical_cores"] == 10 and cpu["logical_cpus"] == 12
    assert cpu["supports_avx2"] is True and cpu["supports_avx512"] is False


# --- safety ------------------------------------------------------------------------
def test_root_tool_degrades_without_sudo():
    r = reg(allow_sudo=False).call("get_memory_slots")
    assert r["data"]["total_visible_to_os"] == "15.4 GiB"
    assert "needs root" in r["missing"][0]


def test_unknown_command_and_tool_rejected():
    ex = FixtureExecutor(FIX)
    assert not ex.run("rm -rf /").ok
    assert "error" in reg().call("run_shell")


def test_file_reads_are_allow_listed():
    assert not _allowed_path("/etc/shadow")
    assert not _allowed_path("/sys/../etc/shadow")
    assert _allowed_path("/sys/class/dmi/id/product_name")
    assert FixtureExecutor(FIX).read("/etc/passwd") is None


def test_commands_are_fixed_read_only_argv():
    readonly = {"lscpu", "free", "lsblk", "lspci", "lsusb", "df", "nvidia-smi", "dmidecode"}
    for c in COMMANDS.values():
        assert c.binary in readonly
        assert all(";" not in a and "|" not in a and "&" not in a for a in c.args)


def test_real_executor_uses_no_shell(monkeypatch):
    seen = {}

    def fake_run(argv, **kw):
        seen.update(kw, argv=argv)
        raise OSError("stop")

    monkeypatch.setattr("subprocess.run", fake_run)
    ex = Executor()
    ex.binaries["free"] = "/usr/bin/free"
    ex.run("free")
    assert seen["shell"] is False and seen["argv"] == ["/usr/bin/free", "-b"]


def test_missing_binary_hides_tool(tmp_path):
    (tmp_path / "commands").mkdir()
    (tmp_path / "commands" / "free.txt").write_text((FIX / "commands" / "free.txt").read_text())
    r = ToolRegistry(FixtureExecutor(tmp_path))
    assert "get_memory_usage" in r.tools and "get_gpu_info" not in r.tools


# --- agent loop with a scripted fake model ----------------------------------------
class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        self.calls.append([m.copy() for m in messages])
        return self.replies.pop(0)


def tool_reply(*names):
    return ChatResult("", [ToolCall(n, {}) for n in names],
                      {"tool_calls": [{"function": {"name": n, "arguments": {}}} for n in names]})


def test_agent_calls_tools_then_answers():
    llm = ScriptedLLM([tool_reply("get_memory_slots"),
                       ChatResult("You have 16.0 GiB in 1 of 2 slots; add up to 32.0 GiB.")])
    t = HardwareAgent(llm, reg()).ask("Can I add more RAM?")
    assert t.tool_calls == ["get_memory_slots"] and not t.unverified_numbers
    assert any(m["role"] == "tool" for m in llm.calls[1])


def test_grounding_check_catches_invented_numbers():
    llm = ScriptedLLM([tool_reply("get_memory_slots"),
                       ChatResult("You can add up to 128 GB."),
                       ChatResult("You can add up to 128 GB.")])
    t = HardwareAgent(llm, reg()).ask("Can I add more RAM?")
    assert t.unverified_numbers == ["128"]
    assert "could not verify 128" in t.answer


def test_grounding_retry_fixes_answer():
    llm = ScriptedLLM([tool_reply("get_memory_slots"),
                       ChatResult("Board max is 128 GB."),
                       ChatResult("Board max is 64.0 GiB.")])
    t = HardwareAgent(llm, reg()).ask("Max RAM?")
    assert t.answer == "Board max is 64.0 GiB." and not t.unverified_numbers


def test_keyword_fallback_when_model_skips_tools():
    llm = ScriptedLLM([ChatResult("Probably SATA."), ChatResult("Yes, it is an NVMe SSD.")])
    t = HardwareAgent(llm, reg()).ask("Is my SSD NVMe?")
    assert t.tool_calls == ["get_storage_devices"]


def test_follow_up_reuses_conversation():
    llm = ScriptedLLM([tool_reply("get_memory_slots"), ChatResult("16.0 GiB installed."),
                       tool_reply("get_gpu_info"), ChatResult("Intel Iris Xe integrated graphics.")])
    agent = HardwareAgent(llm, reg())
    agent.ask("How much RAM?")
    agent.ask("and what about the GPU?")
    roles = [m["role"] for m in llm.calls[-1]]
    assert roles.count("user") == 2 and roles.count("tool") == 2


@pytest.mark.parametrize("q", ["what's the capital of France?", "tell me a joke"])
def test_non_hardware_question_runs_no_tools(q):
    llm = ScriptedLLM([ChatResult("I only answer hardware questions.")])
    assert HardwareAgent(llm, reg()).ask(q).tool_calls == []
