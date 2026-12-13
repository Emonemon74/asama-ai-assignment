"""HWQA command line.

    hwqa                      interactive chat
    hwqa ask "Is my SSD NVMe?"
    hwqa tools                show which tools work on this machine and why not
    hwqa run get_memory_slots print one tool's structured output (no LLM)

Options: --allow-sudo, --fixture DIR, --model NAME, --verbose
"""

from __future__ import annotations

import argparse
import json
import platform
import sys

try:  # arrow keys and history in the chat prompt (otherwise they print ^[[A)
    import readline  # noqa: F401
except ImportError:  # e.g. Windows
    pass

from common.llm import DEFAULT_MODEL, LLMUnavailable, OllamaLLM

from .agent import HardwareAgent
from .executor import Executor, FixtureExecutor
from .tools import TOOLS, ToolRegistry

DIM, BOLD, CYAN, YELLOW, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[0m"


def build(args) -> ToolRegistry:
    if args.fixture:
        ex = FixtureExecutor(args.fixture, allow_sudo=args.allow_sudo)
    else:
        if platform.system() != "Linux":
            sys.exit("HWQA inspects Linux hardware. On another OS, run with --fixture fixtures/thinkpad-e14 "
                     "or inside a Linux VM/container.")
        ex = Executor(allow_sudo=args.allow_sudo)
    return ToolRegistry(ex)


def cmd_tools(reg: ToolRegistry) -> None:
    print(f"{BOLD}Commands{RESET}")
    for key, state in reg.ex.capabilities().items():
        colour = CYAN if state in ("ok", "sudo") else YELLOW
        print(f"  {key:18} {colour}{state}{RESET}")
    print(f"\n{BOLD}Tools offered to the model{RESET}")
    for t in TOOLS:
        mark = f"{CYAN}yes{RESET}" if t.name in reg.tools else f"{YELLOW}no (no source available){RESET}"
        print(f"  {t.name:22} {mark}")


def answer(agent: HardwareAgent, q: str, verbose: bool) -> None:
    try:
        turn = agent.ask(q)
    except LLMUnavailable as e:
        print(f"{YELLOW}{e}\nIs Ollama running? Try: ollama serve{RESET}")
        return
    if verbose and turn.tool_calls:
        print(f"{DIM}  tools: {', '.join(turn.tool_calls)}{RESET}")
    print(f"{CYAN}hwqa>{RESET} {turn.answer}\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="hwqa", description="Ask questions about this Linux machine's hardware.")
    ap.add_argument("command", nargs="?", default="chat", choices=["chat", "ask", "tools", "run"])
    ap.add_argument("text", nargs="*")
    ap.add_argument("--allow-sudo", action="store_true",
                    help="run root-only tools (dmidecode) via `sudo -n`; needs the sudoers rule from the README")
    ap.add_argument("--fixture", help="replay captured outputs from this directory instead of the real system")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("-v", "--verbose", action="store_true", help="show which tools were called")
    args = ap.parse_args(argv)

    reg = build(args)
    if args.command == "tools":
        return cmd_tools(reg)
    if args.command == "run":
        name = args.text[0] if args.text else ""
        print(json.dumps(reg.call(name), indent=2, default=str))
        return

    agent = HardwareAgent(OllamaLLM(model=args.model), reg)
    if args.command == "ask":
        return answer(agent, " ".join(args.text), args.verbose)

    print(f"{BOLD}HWQA{RESET} - ask about this computer's hardware. {DIM}Model: {args.model} (local). "
          f"Commands: /tools  /reset  /quit{RESET}\n")
    while True:
        try:
            q = input(f"{BOLD}you>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/tools":
            cmd_tools(reg)
            continue
        if q == "/reset":
            agent.reset()
            print(f"{DIM}conversation cleared{RESET}")
            continue
        if q.startswith("/"):  # never send a mistyped command to the model
            print(f"{YELLOW}unknown command {q!r}; use /tools, /reset or /quit{RESET}")
            continue
        answer(agent, q, args.verbose)


if __name__ == "__main__":
    main()
