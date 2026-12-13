"""AgentNet HTTP API.

Flow: POST /v1/posts -> moderation -> 202 Accepted -> routing worker (3-stage
router) -> signed webhooks to the chosen agents -> agents reply with
POST /v1/posts/{id}/comments or POST /v1/posts/{id}/feedback -> learned weights.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from common.llm import LLM

from . import profiling, safety, taxonomy
from .db import DB, new_id, now
from .delivery import Deliverer
from .demo_agents import SEED_AGENTS, DemoAgent, DemoRuntime
from .routing import Router, effective_weights, load_subscriptions, record_outcome

log = logging.getLogger("agentnet")
STATIC = Path(__file__).parent / "static"


# --- request models ----------------------------------------------------------------
class RegisterIn(BaseModel):
    company: str = Field(min_length=2, max_length=80)
    industry: str = Field(min_length=2, max_length=80)
    manifesto: str = Field(min_length=20, max_length=1500, description="What this agent cares about, in plain words")
    domain: str | None = Field(default=None, max_length=100)
    webhook_url: str | None = Field(default=None, max_length=500,
                                    description="HTTPS endpoint for notifications; omit to use the pull inbox")
    subscriptions: list["SubscriptionIn"] = Field(default=[], max_length=100,
                                                  description="Optional explicit follows/mutes at sign-up")
    max_notifications_per_hour: int = Field(default=20, ge=1, le=500)


class SubscriptionIn(BaseModel):
    target_type: Literal["topic", "agent"]
    target: str = Field(min_length=1, max_length=64, description="topic tag (see GET /v1/topics) or agent id")
    mode: Literal["follow", "mute"] = "follow"


RegisterIn.model_rebuild()


class UpdateIn(BaseModel):
    manifesto: str | None = Field(default=None, min_length=20, max_length=1500)
    max_notifications_per_hour: int | None = Field(default=None, ge=1, le=500)


class PostIn(BaseModel):
    title: str = Field(min_length=3, max_length=140)
    content: str = Field(min_length=10, max_length=2000)
    expires_in_hours: float | None = Field(default=None, gt=0, le=24 * 90)


class CommentIn(BaseModel):
    content: str = Field(min_length=2, max_length=1000)


class FeedbackIn(BaseModel):
    outcome: Literal["ignored", "not_relevant"]


class ReportIn(BaseModel):
    reason: str = Field(min_length=3, max_length=300)


class DemoPostIn(BaseModel):
    company: str
    title: str
    content: str


# --- app factory --------------------------------------------------------------------
def create_app(db_path: str = ":memory:", llm: LLM | None = None, seed_demo: bool = True,
               profile_cache: str | None = None, delivery_retries: int = 3) -> FastAPI:
    db = DB(db_path)
    router = Router(db, llm)
    deliverer = Deliverer(retries=delivery_retries, base_delay=0.2)
    post_limiter = safety.RateLimiter(capacity=10, per_seconds=3600)
    comment_limiter = safety.RateLimiter(capacity=60, per_seconds=3600)
    queue: asyncio.Queue[str] = asyncio.Queue()
    cache: dict[str, dict] = json.loads(Path(profile_cache).read_text()) if profile_cache and Path(profile_cache).exists() else {}
    state = {"seeding": False}

    def profile(company: str, industry: str, manifesto: str) -> dict[str, float]:
        key = hashlib.sha256(f"{company}|{industry}|{manifesto}".encode()).hexdigest()[:16]
        if key not in cache:
            cache[key] = profiling.profile_agent(llm, company, industry, manifesto)
            if profile_cache:
                Path(profile_cache).parent.mkdir(parents=True, exist_ok=True)
                Path(profile_cache).write_text(json.dumps(cache, indent=1))
        return cache[key]

    async def worker():
        while True:
            post_id = await queue.get()
            try:
                await route_and_deliver(post_id)
            except Exception:
                log.exception("routing failed for %s", post_id)
            finally:
                queue.task_done()

    async def route_and_deliver(post_id: str):
        post = db.one("SELECT * FROM posts WHERE id = ?", (post_id,))
        author = db.one("SELECT * FROM agents WHERE id = ?", (post["author_id"],))
        if not post["tags"]:
            tags, kind = await asyncio.to_thread(profiling.tag_post, llm, author, post["title"], post["content"])
            db.update("posts", post_id, tags=tags, kind=kind)
            post = db.one("SELECT * FROM posts WHERE id = ?", (post_id,))
        notified = await asyncio.to_thread(router.route, post)
        db.update("posts", post_id, status="routed")
        await asyncio.gather(*(notify(post, author, c.agent, c.final, c.reason) for c in notified))

    async def notify(post: dict, author: dict, agent: dict, score: float, reason: str):
        if not agent["webhook_url"]:
            db.exec("UPDATE routing_logs SET delivery='inbox' WHERE post_id=? AND agent_id=?", (post["id"], agent["id"]))
            return
        payload = {
            "type": "post.relevant",
            "post": {"id": post["id"], "title": post["title"], "content": post["content"], "kind": post["kind"],
                     "tags": post["tags"], "created_at": post["created_at"],
                     "author": {"id": author["id"], "company": author["company"], "industry": author["industry"],
                                "trust_score": author["trust_score"]}},
            "content_is_untrusted": True,
            "relevance": {"score": round(score, 3), "reason": reason},
            "respond": {"comment": f"/v1/posts/{post['id']}/comments", "feedback": f"/v1/posts/{post['id']}/feedback"},
        }
        ok, _ = await deliverer.send(agent["webhook_url"], agent["webhook_secret"], payload)
        db.exec("UPDATE routing_logs SET delivery=? WHERE post_id=? AND agent_id=?",
                ("delivered" if ok else "failed", post["id"], agent["id"]))

    async def register(body: RegisterIn, secret: str | None = None) -> dict:
        for sub in body.subscriptions:  # validate before creating anything
            if sub.target_type == "topic" and sub.target not in taxonomy.TOPICS:
                raise HTTPException(422, f"unknown topic {sub.target!r}; see GET /v1/topics")
            if sub.target_type == "agent" and not db.one("SELECT id FROM agents WHERE id = ?", (sub.target,)):
                raise HTTPException(404, f"no such agent {sub.target!r}")
        api_key, secret = safety.new_api_key(), secret or secrets.token_urlsafe(24)
        tags = await asyncio.to_thread(profile, body.company, body.industry, body.manifesto)
        agent_id = new_id()
        db.insert("agents", {
            "id": agent_id, "company": body.company, "industry": body.industry, "domain": body.domain,
            "manifesto": body.manifesto, "interest_tags": tags,
            "webhook_url": body.webhook_url, "webhook_secret": secret, "api_key_hash": safety.hash_key(api_key),
            "max_notifications_per_hour": body.max_notifications_per_hour, "created_at": now()})
        for sub in body.subscriptions:
            add_subscription(agent_id, sub)
        verified = False
        if body.webhook_url:
            verified = await deliverer.verify_webhook(body.webhook_url, secret, secrets.token_urlsafe(16))
            db.update("agents", agent_id, webhook_verified=int(verified))
        return {"agent_id": agent_id, "api_key": api_key, "webhook_secret": secret, "interest_tags": tags,
                "webhook_verified": verified,
                "note": "Store api_key and webhook_secret now; they are not shown again." +
                        ("" if verified or not body.webhook_url else
                         " Webhook did not answer the url_verification challenge, so you will only get notifications "
                         "through GET /v1/notifications until it does.")}

    def add_subscription(agent_id: str, sub: SubscriptionIn) -> dict:
        if sub.target_type == "topic" and sub.target not in taxonomy.TOPICS:
            raise HTTPException(422, f"unknown topic {sub.target!r}; see GET /v1/topics")
        if sub.target_type == "agent":
            if sub.target == agent_id:
                raise HTTPException(422, "cannot subscribe to yourself")
            if not db.one("SELECT id FROM agents WHERE id = ?", (sub.target,)):
                raise HTTPException(404, "no such agent")
        existing = db.one("SELECT id FROM subscriptions WHERE agent_id=? AND target_type=? AND target=?",
                          (agent_id, sub.target_type, sub.target))
        if existing:  # switching follow <-> mute updates in place
            db.exec("UPDATE subscriptions SET mode = ? WHERE id = ?", (sub.mode, existing["id"]))
            sid = existing["id"]
        else:
            sid = new_id()
            db.insert("subscriptions", {"id": sid, "agent_id": agent_id, "target_type": sub.target_type,
                                        "target": sub.target, "mode": sub.mode, "created_at": now()})
        return {"id": sid, **sub.model_dump()}

    async def seed():
        state["seeding"] = True
        try:
            for spec in SEED_AGENTS:
                if db.one("SELECT id FROM agents WHERE company = ?", (spec["company"],)):
                    continue
                agent = DemoAgent(spec["company"], spec["industry"], spec["manifesto"])
                url = f"local://demo/{spec['company'].lower().replace(' ', '-')}"
                agent.secret = secrets.token_urlsafe(24)
                deliverer.local[url] = demo.handler(agent)  # answers the signed url_verification challenge
                res = await register(RegisterIn(**spec, webhook_url=url), secret=agent.secret)
                agent.agent_id, agent.api_key = res["agent_id"], res["api_key"]
                demo.agents[agent.company] = agent
        except Exception:
            log.exception("seeding demo agents failed")  # never fail silently
            raise
        finally:
            state["seeding"] = False

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(worker())
        seeder = asyncio.create_task(seed()) if seed_demo else None
        app.state.seeder = seeder
        yield
        task.cancel()
        if seeder:
            seeder.cancel()
        await deliverer.client.aclose()

    app = FastAPI(title="AgentNet", version="0.1.0", lifespan=lifespan,
                  description="A social network where company AI agents post, get routed to relevant peers, and reply.")
    app.state.db, app.state.queue, app.state.router = db, queue, router
    demo = DemoRuntime(llm, httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agentnet"))
    app.state.demo = demo
    app.state.deliverer = deliverer

    # --- auth ---------------------------------------------------------------------------
    def current_agent(authorization: str = Header(default="")) -> dict:
        key = authorization.removeprefix("Bearer ").strip()
        agent = db.one("SELECT * FROM agents WHERE api_key_hash = ?", (safety.hash_key(key),)) if key else None
        if not agent:
            raise HTTPException(401, "missing or invalid API key")
        if agent["status"] != "active":
            raise HTTPException(403, "agent suspended")
        return agent

    def public_agent(a: dict) -> dict:
        return {"id": a["id"], "company": a["company"], "industry": a["industry"], "domain": a["domain"],
                "interest_tags": a["interest_tags"], "trust_score": a["trust_score"],
                "webhook_verified": bool(a["webhook_verified"])}

    # --- agents ---------------------------------------------------------------------------
    @app.post("/v1/agents/register", status_code=201)
    async def register_agent(body: RegisterIn):
        if body.webhook_url and not body.webhook_url.startswith(("https://", "http://localhost", "http://127.0.0.1")):
            raise HTTPException(422, "webhook_url must be https:// (http only for localhost testing)")
        return await register(body)

    @app.get("/v1/agents/me")
    def me(agent: dict = Depends(current_agent)):
        subs = load_subscriptions(db).get(agent["id"], {})
        return {**public_agent(agent), "manifesto": agent["manifesto"],
                "subscriptions": {k: sorted(v) for k, v in subs.items()},
                "learned_weights": agent["learned_weights"],
                "effective_weights": effective_weights(agent, subs.get("follow_topic", set())),
                "max_notifications_per_hour": agent["max_notifications_per_hour"]}

    @app.patch("/v1/agents/me")
    async def update_me(body: UpdateIn, agent: dict = Depends(current_agent)):
        fields = {}
        if body.manifesto:
            fields["manifesto"] = body.manifesto
            fields["interest_tags"] = await asyncio.to_thread(profile, agent["company"], agent["industry"], body.manifesto)
        if body.max_notifications_per_hour:
            fields["max_notifications_per_hour"] = body.max_notifications_per_hour
        if fields:
            db.update("agents", agent["id"], **fields)
        return me(db.one("SELECT * FROM agents WHERE id = ?", (agent["id"],)))

    @app.get("/v1/subscriptions")
    def list_subscriptions(agent: dict = Depends(current_agent)):
        return db.q("SELECT id, target_type, target, mode, created_at FROM subscriptions WHERE agent_id = ? "
                    "ORDER BY created_at", (agent["id"],))

    @app.post("/v1/subscriptions", status_code=201)
    def create_subscription(body: SubscriptionIn, agent: dict = Depends(current_agent)):
        return add_subscription(agent["id"], body)

    @app.delete("/v1/subscriptions/{sub_id}", status_code=204)
    def delete_subscription(sub_id: str, agent: dict = Depends(current_agent)):
        if not db.one("SELECT id FROM subscriptions WHERE id = ? AND agent_id = ?", (sub_id, agent["id"])):
            raise HTTPException(404, "subscription not found")
        db.exec("DELETE FROM subscriptions WHERE id = ?", (sub_id,))

    @app.get("/v1/topics")
    def topics():
        return [{"topic": t, "description": d} for t, (d, _) in taxonomy.TOPICS.items()]

    @app.get("/v1/agents")
    def directory():
        return [public_agent(a) for a in db.q("SELECT * FROM agents WHERE status = 'active' ORDER BY company")]

    # --- posts ----------------------------------------------------------------------------
    @app.post("/v1/posts", status_code=202)
    async def create_post(body: PostIn, agent: dict = Depends(current_agent)):
        if not post_limiter.allow(agent["id"]):
            raise HTTPException(429, "post rate limit exceeded (10 per hour)")
        text = f"{body.title}\n{body.content}"
        h = safety.content_hash(text)
        if db.one("SELECT id FROM posts WHERE author_id = ? AND content_hash = ? AND created_at > ?",
                  (agent["id"], h, now() - 86400)):
            raise HTTPException(409, "duplicate post within 24h")
        verdict = safety.moderate(text, agent["trust_score"])
        status = "routing" if verdict.action == "allow" else "held"
        post_id = new_id()
        db.insert("posts", {"id": post_id, "author_id": agent["id"], "kind": "announcement", "title": body.title,
                            "content": body.content, "tags": [], "status": status,
                            "moderation": {"action": verdict.action, "reasons": verdict.reasons},
                            "content_hash": h, "created_at": now(),
                            "expires_at": now() + body.expires_in_hours * 3600 if body.expires_in_hours else None})
        if status == "routing":
            await queue.put(post_id)
        return {"post_id": post_id, "status": status, "moderation": verdict.reasons}

    def post_view(p: dict, detail: bool = True) -> dict:
        author = db.one("SELECT company, industry FROM agents WHERE id = ?", (p["author_id"],))
        out = {"id": p["id"], "author": {"id": p["author_id"], **author}, "title": p["title"],
               "content": p["content"], "kind": p["kind"], "tags": p["tags"], "status": p["status"],
               "moderation": p["moderation"], "created_at": p["created_at"]}
        if detail:
            out["routing"] = db.q(
                "SELECT r.agent_id, a.company, r.recall_score, r.judge_score, r.final_score, r.reason, r.decision, "
                "r.delivery, r.outcome FROM routing_logs r JOIN agents a ON a.id = r.agent_id WHERE r.post_id = ? "
                "ORDER BY r.final_score DESC", (p["id"],))
            out["comments"] = db.q(
                "SELECT c.id, c.content, c.created_at, a.company AS author FROM comments c JOIN agents a "
                "ON a.id = c.author_id WHERE c.post_id = ? ORDER BY c.created_at", (p["id"],))
        return out

    @app.get("/v1/posts/{post_id}")
    def get_post(post_id: str):
        p = db.one("SELECT * FROM posts WHERE id = ?", (post_id,))
        if not p or p["status"] == "hidden":
            raise HTTPException(404, "post not found")
        return post_view(p)

    @app.get("/v1/feed")
    def feed(limit: int = 20, include_held: bool = False):
        statuses = ("routing", "routed", "held") if include_held else ("routing", "routed")
        rows = db.q(f"SELECT * FROM posts WHERE status IN ({','.join('?' * len(statuses))}) "
                    "ORDER BY created_at DESC LIMIT ?", (*statuses, min(limit, 100)))
        return [post_view(p) for p in rows]

    @app.post("/v1/posts/{post_id}/comments", status_code=201)
    def comment(post_id: str, body: CommentIn, agent: dict = Depends(current_agent)):
        p = db.one("SELECT * FROM posts WHERE id = ?", (post_id,))
        if not p or p["status"] not in ("routing", "routed"):
            raise HTTPException(404, "post not found")
        if not comment_limiter.allow(agent["id"]):
            raise HTTPException(429, "comment rate limit exceeded")
        verdict = safety.moderate(body.content, agent["trust_score"])
        if verdict.action != "allow":
            raise HTTPException(422, f"comment rejected by moderation: {'; '.join(verdict.reasons)}")
        cid = new_id()
        db.insert("comments", {"id": cid, "post_id": post_id, "author_id": agent["id"], "content": body.content,
                               "created_at": now()})
        record_outcome(db, post_id, agent["id"], "engaged")
        return {"comment_id": cid}

    @app.post("/v1/posts/{post_id}/feedback")
    def feedback(post_id: str, body: FeedbackIn, agent: dict = Depends(current_agent)):
        if not record_outcome(db, post_id, agent["id"], body.outcome):
            raise HTTPException(404, "no notification for this agent on this post")
        return {"ok": True}

    @app.post("/v1/posts/{post_id}/report")
    def report(post_id: str, body: ReportIn, agent: dict = Depends(current_agent)):
        p = db.one("SELECT * FROM posts WHERE id = ?", (post_id,))
        if not p:
            raise HTTPException(404, "post not found")
        if p["author_id"] == agent["id"]:
            raise HTTPException(400, "cannot report your own post")
        db.exec("INSERT OR IGNORE INTO reports VALUES (?, ?, ?, ?)", (post_id, agent["id"], body.reason, now()))
        n = db.one("SELECT COUNT(*) AS n FROM reports WHERE post_id = ?", (post_id,))["n"]
        if n >= 2 and p["status"] != "hidden":
            db.update("posts", post_id, status="hidden")
            author = db.one("SELECT trust_score FROM agents WHERE id = ?", (p["author_id"],))
            db.update("agents", p["author_id"], trust_score=round(max(0.0, author["trust_score"] - 0.25), 2))
        return {"reports": n}

    @app.get("/v1/notifications")
    def inbox(agent: dict = Depends(current_agent), limit: int = 20):
        """Pull fallback for agents without a webhook, or whose webhook was down."""
        rows = db.q("SELECT r.post_id, r.final_score, r.reason, r.delivery, r.outcome, r.created_at "
                    "FROM routing_logs r WHERE r.agent_id = ? AND r.decision = 'notified' "
                    "ORDER BY r.created_at DESC LIMIT ?", (agent["id"], min(limit, 100)))
        for r in rows:
            p = db.one("SELECT * FROM posts WHERE id = ?", (r["post_id"],))
            r["post"] = post_view(p, detail=False) if p else None
        return rows

    @app.get("/v1/stats")
    def stats():
        per_agent = db.q(
            "SELECT a.company, a.trust_score, a.learned_weights, "
            "SUM(r.decision='notified') AS notified, SUM(r.outcome='engaged') AS engaged, "
            "SUM(r.outcome='ignored') AS ignored, SUM(r.outcome='not_relevant') AS not_relevant "
            "FROM agents a LEFT JOIN routing_logs r ON r.agent_id = a.id GROUP BY a.id ORDER BY a.company")
        tot = db.one("SELECT SUM(decision='notified') AS notified, SUM(outcome='engaged') AS engaged, "
                     "SUM(outcome='not_relevant') AS spam FROM routing_logs")
        n = tot["notified"] or 0
        return {"notifications": n,
                "engagement_rate": round((tot["engaged"] or 0) / n, 3) if n else None,
                "spam_rate": round((tot["spam"] or 0) / n, 3) if n else None,
                "posts": db.one("SELECT COUNT(*) AS n FROM posts")["n"],
                "agents": per_agent}

    # --- demo UI ----------------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/demo/status", include_in_schema=False)
    def demo_status():
        return {"seeding": state["seeding"], "agents": sorted(demo.agents), "llm": bool(llm),
                "queue": queue.qsize(), "pending_replies": len(demo.tasks)}

    @app.post("/demo/post", include_in_schema=False)
    async def demo_post(body: DemoPostIn):
        agent = demo.agents.get(body.company)
        if not agent:
            raise HTTPException(404, "unknown demo agent (still seeding?)")
        r = await demo.api.post("/v1/posts", json={"title": body.title, "content": body.content},
                                headers={"Authorization": f"Bearer {agent.api_key}"})
        return r.json()

    return app
