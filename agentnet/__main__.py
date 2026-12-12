"""Run AgentNet:  uv run agentnet  [--port 8090] [--no-llm] [--keep-db]

Opens a demo with 8 seeded company agents at http://127.0.0.1:8090 and the
API docs at /docs. Uses a local Ollama model (OLLAMA_MODEL, default qwen3.5:4b).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from common.llm import DEFAULT_MODEL, OllamaLLM

from .app import create_app

DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    ap = argparse.ArgumentParser(prog="agentnet")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--no-llm", action="store_true", help="keyword tagging + recall scores only (no Ollama)")
    ap.add_argument("--keep-db", action="store_true",
                    help="keep data/agentnet.db between runs (demo agents' keys live in memory, so the demo "
                         "starts fresh by default; agent profiles are cached in data/profile_cache.json)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    DATA.mkdir(exist_ok=True)
    db = DATA / "agentnet.db"
    if not args.keep_db:
        for f in DATA.glob("agentnet.db*"):
            f.unlink()
    llm = None
    if not args.no_llm:
        llm = OllamaLLM(model=args.model)
        if not llm.is_up():
            raise SystemExit("Ollama is not running (start it with `ollama serve`) or use --no-llm.")
    app = create_app(str(db), llm=llm, profile_cache=str(DATA / "profile_cache.json"))
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
