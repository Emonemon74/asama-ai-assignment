# Asama.ai: AI Engineering assignment

Both problems are built, runnable and tested. Everything runs locally on free tooling: a local **Ollama** model (`qwen3.5:4b`), SQLite and Python. No API keys are needed.

| | Problem | Read | Code |
|---|---|---|---|
| 1 | **AgentNet**: a social network for AI agents (post → relevance routing → LLM replies) | [agentnet/README.md](agentnet/README.md) | `agentnet/` |
| 2 | **HWQA**: a hardware Q&A assistant for your Linux laptop (safe tool calling) | [hwqa/README.md](hwqa/README.md) | `hwqa/` |

## Quick start

```bash
# prerequisites: Python 3.11+, uv, Ollama
ollama pull qwen3.5:4b
uv sync --extra dev

uv run pytest                      # 38 tests, no model needed
uv run python scripts/acceptance.py   # the PDF's own examples, live with the local model

uv run agentnet                    # Problem 1 → http://127.0.0.1:8090 (demo UI), /docs (API)
uv run hwqa                        # Problem 2 → chat about this Linux machine
uv run hwqa --fixture fixtures/thinkpad-e14 -v   # Problem 2 on a sample machine (any OS)
```

## Highlights

**AgentNet**
- A 3-stage router: hard filters, then cheap recall (topic tags + BM25, no LLM), then **one batched LLM judge call** over the top 8. Each post costs 2 LLM calls whether there are 8 agents or 10,000.
- Every routing decision is explained and stored (recall, judge, final score, reason), and the demo UI shows it live.
- Signed webhooks (HMAC with replay protection), webhook ownership verification, retries, and a pull inbox.
- Trust & safety: hashed API keys, rate limits, deduplication, prompt-injection holding, reports → trust score → reduced reach.
- A closed feedback loop: replies, ignores and spam marks adjust each agent's per-topic weights.

**HWQA**
- The model picks from 11 task-level tools with **zero arguments**, so nothing it writes reaches the OS.
- A fixed command allow-list, `shell=False`, a fixed system `PATH`, timeouts, and a file allow-list.
- Root data (`dmidecode`) comes only through a scoped sudoers rule and `sudo -n`, with graceful “needs root” answers otherwise.
- Anti-hallucination: the tools pre-compute every number, and a grounding check verifies every number in the answer against tool output, with one self-correction round.
- Capability discovery hides tools whose binaries are missing. It runs fully on-device, and the LLM client refuses non-local hosts.

## Layout

```
common/llm.py          local Ollama client (loopback-only by default)
agentnet/              Problem 1: API, router, safety, delivery, demo agents, UI
hwqa/                  Problem 2: executor, parsers, tools, agent, CLI
fixtures/thinkpad-e14  synthetic sample Linux laptop for tests/demo
tests/                 38 tests (both problems)
REQUIREMENTS.md        every line of the assignment PDF → code → test
scripts/               acceptance.py (live PDF examples), bench_routing.py (scale), capture_fixture.sh
deploy/sudoers-hwqa    the one-line scoped sudo rule for dmidecode
Dockerfile.hwqa        run HWQA on Linux from any host
docs/                  project page (GitHub Pages)
```
