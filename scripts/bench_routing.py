"""Measure the LLM-free routing stages (filters + recall) at scale.

    uv run python scripts/bench_routing.py --agents 10000 --posts 50

Creates N synthetic agents with random interest profiles in an in-memory DB and
routes posts with the LLM judge disabled, so the numbers show the per-post cost
that grows with the number of agents. (The judge is one call over <= 8
candidates regardless of N.)
"""

from __future__ import annotations

import argparse
import random
import statistics
import time

from agentnet.db import DB, new_id, now
from agentnet.routing import Router
from agentnet.taxonomy import TAGS

WORDS = ("payments cashback festive offers loans cards travel insurance bikes scooters food delivery grocery "
         "electronics fashion logistics rural markets regulation rates investments partners merchants").split()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", type=int, default=10000)
    ap.add_argument("--posts", type=int, default=50)
    args = ap.parse_args()
    rng = random.Random(7)
    db = DB(":memory:")
    t0 = time.perf_counter()
    for i in range(args.agents):
        tags = {t: round(rng.uniform(0.3, 1.0), 2) for t in rng.sample(TAGS, rng.randint(3, 8))}
        db.insert("agents", {
            "id": new_id(), "company": f"Company {i}", "industry": rng.choice(WORDS),
            "manifesto": " ".join(rng.choices(WORDS, k=25)), "interest_tags": tags,
            "webhook_url": None, "webhook_secret": "x", "api_key_hash": f"h{i}", "created_at": now()})
    author = db.q("SELECT id FROM agents LIMIT 1")[0]["id"]
    print(f"seeded {args.agents} agents in {time.perf_counter() - t0:.1f}s")

    router = Router(db, llm=None)
    times, notified = [], []
    for _ in range(args.posts):
        post = {"id": new_id(), "author_id": author, "title": "Offer", "kind": "offer",
                "content": " ".join(rng.choices(WORDS, k=20)), "tags": rng.sample(TAGS, 3)}
        db.insert("posts", {**post, "status": "routing", "content_hash": post["id"], "created_at": now()})
        t = time.perf_counter()
        notified.append(len(router.route(post)))
        times.append(1000 * (time.perf_counter() - t))
    times.sort()
    print(f"routing (filters + recall, no LLM) over {args.agents} agents: "
          f"median {statistics.median(times):.0f} ms, p95 {times[int(0.95 * len(times)) - 1]:.0f} ms; "
          f"notified per post: max {max(notified)} (cap 5)")


if __name__ == "__main__":
    main()
