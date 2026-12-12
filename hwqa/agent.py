"""The chat loop: question -> tool calls -> grounded answer.

Accuracy measures (small local models hallucinate specs readily):
  1. The model may only learn facts through tools; the system prompt forbids
     answering hardware facts from memory.
  2. Tools return pre-computed, human-readable values, so the model copies
     numbers instead of computing them.
  3. A grounding check compares every number in the final answer against the
     tool outputs. Unsupported numbers trigger one self-correction round; if any
     remain, the answer is shipped with an explicit "unverified" note.
  4. If the model answers a hardware question without calling any tool, a small
     keyword router runs the obvious tools and asks again.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from common.llm import LLM, ChatResult

from .tools import ToolRegistry

SYSTEM_PROMPT = """You are HWQA, an assistant that answers questions about THIS Linux computer's hardware.

Rules:
- You know nothing about this machine except what tools return. Always call the relevant tool(s) before answering a hardware question; call several if needed. Earlier tool results in this conversation can be reused for follow-up questions.
- Use only values present in tool results. Copy numbers exactly as given (e.g. "15.5 GiB"); do not compute new numbers or assume typical specs.
- If a tool lists something under "missing" or returns no data, say plainly that you cannot determine it and why (e.g. needs root, tool not installed). Never guess.
- For upgrade questions ("can I add RAM?"), state the current situation first (how much is installed and in how many of how many slots), then the board maximum and what can be added. If a result has an "upgrade_summary" field, base the answer on it.
- Do not add claims the tool results don't support, such as whether a part can be upgraded, typical performance, or what the user should buy, unless a tool result states it.
- If a result includes a "caveat" or "note" that matters for the answer, mention it briefly.
- Answer in plain language, 1-4 sentences, for a non-expert. No markdown tables.
- Non-hardware questions: say you only answer questions about this computer's hardware."""

# Fallback router used only when the model skips tools on a hardware question.
KEYWORDS = {
    "get_memory_slots": r"\b(ram|memory)\b.*\b(add|upgrade|slot|max|more|stick|module|ddr)\b|\b(slot|ddr\d?)\b",
    "get_memory_usage": r"\b(ram|memory)\b",
    "get_cpu_info": r"\b(cpu|processor|core|cores|thread|ghz|avx|virtuali[sz]ation)\b",
    "get_storage_devices": r"\b(ssd|nvme|hdd|disk|drive|storage|sata)\b",
    "get_disk_usage": r"\b(space|full|free space|df)\b",
    "get_gpu_info": r"\b(gpu|graphics|nvidia|radeon|vram|video card|cuda)\b",
    "get_battery_info": r"\b(battery|charge|cycle)\b",
    "get_network_adapters": r"\b(wifi|wi-fi|wireless|ethernet|network|lan)\b",
    "get_usb_devices": r"\busb\b",
    "get_temperatures": r"\b(temp|temperature|hot|thermal|overheat)\b",
    "get_system_overview": r"\b(model|laptop|bios|motherboard|distro|kernel|manufacturer|os|linux)\b",
}

# Numbers that stand alone ("16 GB", "15.5"), not ones inside names like "DDR4" or "nvme0n1".
_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)")


@dataclass
class Turn:
    answer: str
    tool_calls: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)


class HardwareAgent:
    def __init__(self, llm: LLM, registry: ToolRegistry, max_rounds: int = 5):
        self.llm = llm
        self.reg = registry
        self.max_rounds = max_rounds
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.evidence: list[str] = []  # JSON of every tool result this session

    def reset(self) -> None:
        self.messages = self.messages[:1]
        self.evidence.clear()

    # ------------------------------------------------------------------------------
    def ask(self, question: str) -> Turn:
        self.messages.append({"role": "user", "content": question})
        called: list[str] = []
        tools = self.reg.schemas()
        res: ChatResult | None = None

        for _ in range(self.max_rounds):
            res = self.llm.chat(self.messages, tools=tools)
            if not res.tool_calls:
                break
            self.messages.append({"role": "assistant", "content": res.content or "",
                                  "tool_calls": res.raw_message.get("tool_calls", [])})
            for tc in res.tool_calls:
                self._run_tool(tc.name, called)
        assert res is not None

        if not called and not self.evidence and self._looks_hardware(question):
            for name in self._route(question):
                self._run_tool(name, called, synthetic=True)
            res = self.llm.chat(self.messages, tools=None)

        answer = res.content.strip() or "I could not produce an answer."
        unsupported = self._unsupported_numbers(answer, question)
        if unsupported:
            self.messages.append({"role": "assistant", "content": answer})
            self.messages.append({"role": "user", "content":
                f"(system check) These numbers are not in any tool result: {', '.join(unsupported)}. "
                "Rewrite the answer using only values from the tool results, or say you cannot determine them."})
            answer = self.llm.chat(self.messages, tools=None).content.strip() or answer
            self.messages = self.messages[:-2]
            unsupported = self._unsupported_numbers(answer, question)
            if unsupported:
                answer += f"\n\n(Note: I could not verify {', '.join(unsupported)} against your system data.)"
        self.messages.append({"role": "assistant", "content": answer})
        return Turn(answer=answer, tool_calls=called, unverified_numbers=unsupported)

    # ------------------------------------------------------------------------------
    def _run_tool(self, name: str, called: list[str], synthetic: bool = False) -> None:
        result = self.reg.call(name)
        called.append(name)
        payload = json.dumps(result, default=str)
        self.evidence.append(payload)
        if synthetic:
            self.messages.append({"role": "user", "content": f"(tool result for {name}) {payload}"})
        else:
            self.messages.append({"role": "tool", "content": payload, "tool_name": name})

    def _looks_hardware(self, q: str) -> bool:
        return bool(self._route(q))

    def _route(self, q: str) -> list[str]:
        q = q.lower()
        names = [n for n, pat in KEYWORDS.items() if re.search(pat, q) and n in self.reg.tools]
        if "get_memory_slots" in names and "get_memory_usage" in names:
            names.remove("get_memory_usage")
        return names[:3]

    def _unsupported_numbers(self, answer: str, question: str) -> list[str]:
        known = _numbers(" ".join(self.evidence) + " " + question)
        bad = []
        for raw in _NUM.findall(answer):
            v = float(raw)
            if v <= 1:  # "1 slot", "0", list markers: too common to be meaningful
                continue
            if not any(abs(v - k) <= max(0.051, 0.005 * k) for k in known):
                bad.append(raw)
        return sorted(set(bad), key=answer.find)


def _numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]
