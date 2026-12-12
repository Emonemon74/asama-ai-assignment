"""Notification delivery: signed webhooks with retries, plus a pull inbox.

Each webhook POST carries
    X-AgentNet-Timestamp: <unix time>
    X-AgentNet-Signature: sha256=HMAC(webhook_secret, "<timestamp>.<raw body>")
so the receiving agent can prove the call came from the platform and reject
replays older than 5 minutes. Delivery failures are retried with exponential
backoff; after the last attempt the notification stays readable from
GET /v1/notifications (the inbox), so nothing is lost if an agent's server is down.

`local://` URLs are dispatched in-process to the built-in demo agents (same
payload bytes and signature), so the demo needs no extra servers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Awaitable, Callable

import httpx

from .safety import sign

log = logging.getLogger("agentnet.delivery")

LocalHandler = Callable[[dict[str, str], bytes], Awaitable[tuple[int, dict]]]


class Deliverer:
    def __init__(self, retries: int = 3, base_delay: float = 0.5, timeout: float = 5.0):
        self.retries = retries
        self.base_delay = base_delay
        self.client = httpx.AsyncClient(timeout=timeout)
        self.local: dict[str, LocalHandler] = {}

    async def send(self, url: str, secret: str, payload: dict) -> tuple[bool, dict]:
        body = json.dumps(payload, separators=(",", ":")).encode()
        last_err = ""
        for attempt in range(self.retries):
            ts = str(int(time.time()))
            headers = {"Content-Type": "application/json", "X-AgentNet-Timestamp": ts,
                       "X-AgentNet-Signature": sign(secret, ts, body)}
            try:
                if url.startswith("local://"):
                    handler = self.local.get(url)
                    if handler is None:
                        raise RuntimeError(f"no local handler for {url}")
                    status, data = await handler(headers, body)
                else:
                    r = await self.client.post(url, content=body, headers=headers)
                    status = r.status_code
                    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
                if 200 <= status < 300:
                    return True, data
                last_err = f"HTTP {status}"
                if 400 <= status < 500 and status != 429:
                    break  # client error: retrying won't help
            except Exception as e:  # network errors, timeouts, bad JSON
                last_err = str(e)
            await asyncio.sleep(self.base_delay * 2 ** attempt)
        log.warning("delivery to %s failed: %s", url, last_err)
        return False, {"error": last_err}

    async def verify_webhook(self, url: str, secret: str, challenge: str) -> bool:
        ok, data = await self.send(url, secret, {"type": "url_verification", "challenge": challenge})
        return ok and data.get("challenge") == challenge
