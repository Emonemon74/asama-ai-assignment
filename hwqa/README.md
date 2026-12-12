# HWQA: a hardware Q&A assistant for your Linux laptop

Ask plain questions about the machine you're on (“How much RAM do I have?”, “Is my SSD NVMe?”, “Can I add more RAM, and how much?”). HWQA collects the facts with read-only system tools and answers from those facts only. Everything runs on the laptop: the model is a local Ollama model, and nothing leaves the machine.

```
you> Can I add more RAM, and how much?
  tools: get_memory_slots, get_memory_usage
hwqa> Yes, you can add more RAM. You have one free slot and can add a module of up to 32.0 GiB (DDR4),
      which would bring your total to 48.0 GiB. The board's maximum supported capacity is 64.0 GiB [...].
      However, the firmware's DMI table might be conservative or outdated, so it's best to check the
      laptop vendor's spec sheet before buying.
you> and what about the GPU?
  tools: get_gpu_info
hwqa> The GPU is an integrated Intel Iris Xe Graphics (Alder Lake-UP3 GT2). It's not a discrete graphics
      card, so it cannot be upgraded or replaced.
```
*(Real output, qwen3.5:4b, on the bundled sample machine; [...] = trimmed.)*

## Run it

```bash
ollama pull qwen3.5:4b                       # any Ollama model with tool calling
uv sync
uv run hwqa                                  # chat on this Linux machine
uv run hwqa ask "Is my SSD NVMe?" -v         # one question, show tool calls
uv run hwqa tools                            # what's available here, and why not
uv run hwqa run get_memory_slots             # raw structured output of one tool, no LLM
uv run hwqa --allow-sudo                     # also use root-only data (see "Root" below)
uv run hwqa --fixture fixtures/thinkpad-e14  # replay a captured machine (works on macOS too)
```

Other ways to run it: `docker build -f Dockerfile.hwqa -t hwqa . && docker run --rm -it hwqa` runs it on Linux from any host. `scripts/capture_fixture.sh DIR` captures your own laptop as a fixture.

## Design

```
 question ─► LLM (tool selection) ─► ToolRegistry ─► Executor ─► allow-listed command / file
                ▲                         │ parsers (pure functions)
                │                         ▼
                └──── structured JSON {data, sources, missing}
 answer ◄── grounding check (every number must appear in a tool result)
```

| Layer | File | Responsibility |
|---|---|---|
| Executor | `executor.py` | The **only** code that touches the OS. A fixed table of commands, `shell=False`, timeouts, capped output, a file allow-list. |
| Parsers | `parsers.py` | Pure functions from raw text to normalised dicts, with units already converted. Unit-tested. |
| Tools | `tools.py` | 11 task-level tools with no free-form arguments. Each has fallbacks and reports what is `missing` and why. |
| Agent | `agent.py` | Tool-calling loop, follow-up memory, grounding check, keyword fallback router. |
| CLI | `cli.py` | REPL, `ask`, `tools`, `run`. |

### 1. Tool-calling design: the model picks tools, it never writes commands

The model sees 11 tools: `get_cpu_info`, `get_memory_usage`, `get_memory_slots`, `get_storage_devices`, `get_disk_usage`, `get_gpu_info`, `get_battery_info`, `get_network_adapters`, `get_usb_devices`, `get_temperatures` and `get_system_overview`. They are **task-level** (“memory slots”), not command-level (“run dmidecode”), for three reasons:

* **There are no arguments to abuse.** Every tool takes zero parameters, so nothing the model writes can reach `argv` or a file path. A prompt-injected “run `rm -rf /`” has no tool to go through.
* **Small models choose better between a few clear tools** than they write correct shell pipelines.
* **One tool can combine several sources and fall back between them.** For example, `get_storage_devices` uses `lsblk -J` and falls back to `/sys/block/*`, and `get_gpu_info` combines `lspci` with `nvidia-smi` and `/sys/class/drm`.

Tools return `{"data": …, "sources": […], "missing": […]}`. The `sources` field gives provenance, which is useful in `-v` mode and for debugging. The `missing` field tells the model *what* it cannot know and *why* (“needs root”, “lsblk not installed”), so it can say so instead of filling the gap.

### 2. Safety: read-only, allow-listed, no shell

* **Fixed command table** (`executor.COMMANDS`): `lscpu`, `free`, `lsblk`, `lspci`, `lsusb`, `df`, `nvidia-smi` and `dmidecode -t memory`, each with fixed flags. All of them only inspect the system, and none can modify it.
* **Binaries are resolved once** from a fixed system `PATH` (`/usr/sbin:/usr/bin:…`), not the user's `$PATH`, so a malicious `~/bin/lscpu` is never picked up.
* **`subprocess.run(argv, shell=False)`** with a 5 s timeout, `stdin=/dev/null`, a minimal environment (`LC_ALL=C` keeps parser input stable) and 512 KB of output at most. Because no shell is involved, `;`, `|`, `&&` and `$()` are just characters.
* **File reads** are limited to `/proc/`, `/sys/` and `/etc/os-release`, and are rejected if they contain `..`. Tools build the paths; the model never does.
* **Privacy by omission:** serial numbers, MAC addresses and UUIDs are never collected.
* There is a test for each of these (`tests/test_hwqa.py`). Examples: `shell=False` is asserted on the real executor, and a tool call for `run_shell` is rejected.

### 3. Root (`dmidecode`)

The slot layout and the board's maximum RAM come from the DMI tables, which need root. The options were:

| Option | Verdict |
|---|---|
| Run HWQA as root | ✗ The LLM loop, the HTTP client and the parsers would all run as root. |
| Prompt for a sudo password inside the chat | ✗ The password would pass through the app, and you'd be trained to type it whenever asked. |
| **Scoped sudoers rule + `sudo -n`** | ✓ **Chosen.** `deploy/sudoers-hwqa` allows exactly `/usr/sbin/dmidecode -t memory`, nothing else. HWQA uses it only with `--allow-sudo` and calls `sudo -n` (non-interactive), so it fails fast instead of prompting. |
| Small root helper daemon (Unix socket / polkit) | A good fit for a packaged desktop app; more moving parts than this needs. |

Without root, `get_memory_slots` degrades gracefully. It still reports the RAM visible to the OS, puts “slot layout, module sizes and board maximum (needs root: …)” under `missing`, and the assistant answers (real output): *“I cannot determine if you can add more RAM because the tool requires root access to see the physical slot layout and the motherboard's maximum capacity.”*

### 4. Accuracy: no hallucinated specs

Small local models are the main risk here, so there are four layers of defence:

1. **The tools do the maths.** The parsers convert units (`16 GB` binary → `16.0 GiB`, `4400.0000` MHz → `4.40 GHz`) and compute derived facts such as `slots_free`, `headroom`, `largest_stick_for_free_slot`, `battery health %` and `NVMe vs SATA vs HDD`. The model copies these numbers; it never computes them.
2. **System prompt:** only facts from tools, copy numbers exactly, and say “I can't determine” for anything under `missing`.
3. **Grounding check** (`agent._unsupported_numbers`): every number in the final answer must appear, within rounding, in a tool result or in the question. If one doesn't, the model gets one correction round (“these numbers are not in any tool result: 128”). If any number is still unsupported, the answer is shipped with an explicit note that it couldn't be verified.
4. **Keyword fallback router:** if the model answers a hardware question without calling any tool, HWQA runs the obvious tools itself and asks again, so a lazy model can't answer from its own memory.

Caveats are passed through as data. For example, the DMI “maximum capacity” is sometimes understated by the firmware, and the tool output says so.

### 5. Follow-ups

The whole conversation, including tool results, stays in the message history, so “and what about the GPU?” resolves against the previous turn. Tool results are cached for 60 s, so repeated questions don't re-run commands. `/reset` clears the conversation.

### 6. Portability

* **Capability discovery at start-up:** a tool is offered to the model only if at least one of its sources exists, so a machine without `lspci` never sees `get_gpu_info` and cannot call it. `hwqa tools` shows this table.
* **Distro differences are handled in the parsers.** The JSON from `lscpu -J` is nested on newer util-linux and flat on older versions, with text `lscpu` and `/proc/cpuinfo` as fallbacks. In `lsblk`, `rota` can be a bool or `"0"/"1"`. Batteries report `energy_*` on some laptops and `charge_*` on others. Virtual machines and containers have no DMI or battery data, and the tools report that as `missing`.
* **Locale:** `LC_ALL=C` keeps the output English and the decimal separators stable.
* **Fixtures:** `FixtureExecutor` replays a captured machine, which is how the tests run on any OS. `scripts/capture_fixture.sh` captures a new one and redacts serial numbers.

### 7. Privacy

* The default model is a local Ollama model (`qwen3.5:4b`, about 4 GB, runs on 8 GB laptops), and **no data leaves the machine**.
* The LLM client refuses any non-loopback host unless you explicitly pass `allow_remote=True`.
* A hosted model could be added later, as an explicit opt-in that shows the user what would be sent.

## Tests

`uv run pytest tests/test_hwqa.py` runs 18 tests with no model needed. They cover the parsers against captured output, the safety properties (allow-list, `shell=False`, path traversal, no-sudo degradation, missing binaries) and the agent loop with a scripted model (tool use, the grounding retry, catching an invented number, keyword fallback, follow-ups).

## What I'd do next

* An eval set of around 50 questions × several fixtures, with expected facts, to compare models and prompts. The grounding check already gives a cheap automatic metric.
* Add `smartctl` (disk health) and `upower`, each with its own scoped sudoers line.
* A packaged desktop build that uses a polkit helper instead of sudoers.
