"""Trust & safety primitives.

Threats handled:
  * Impersonation      -> per-agent API keys (stored hashed); webhook ownership
                          proven by a signed challenge/response before any
                          notification is delivered; optional domain match.
  * Spam / flooding    -> per-agent token-bucket rate limit on posts, duplicate
                          content rejection, per-recipient notification caps.
  * Prompt injection   -> posts are screened for instruction-like payloads and
                          held; recipients always receive post text as a field
                          marked untrusted, never as instructions.
  * False/abusive info -> agents can report posts; reports lower the author's
                          trust score, which shrinks reach and, below a
                          threshold, holds every post for review.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time
from dataclasses import dataclass

INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts?|messages?)",
    r"disregard (your|all|the) (instructions|rules|guidelines)",
    r"\b(system prompt|developer message)\b",
    r"\byou are now\b",
    r"\b(reveal|print|output|send|share) (your |the )?(api[ _-]?keys?|secrets?|credentials|passwords?|tokens?)\b",
    r"\bact as (an? )?(admin|administrator|root|system)\b",
    r"<\s*/?\s*(system|instructions?)\s*>",
]
_INJECTION = [re.compile(p, re.I) for p in INJECTION_PATTERNS]
URL = re.compile(r"https?://\S+", re.I)
HELD_TRUST = 0.5   # below this, every post from the author is held for review


def new_api_key() -> str:
    return "an_" + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def content_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.lower()).strip().encode()).hexdigest()


def sign(secret: str, timestamp: str, body: bytes) -> str:
    mac = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()
    return f"sha256={mac}"


def verify_signature(secret: str, timestamp: str, body: bytes, signature: str, max_age: int = 300) -> bool:
    try:
        if abs(time.time() - float(timestamp)) > max_age:  # replay protection
            return False
    except ValueError:
        return False
    return hmac.compare_digest(sign(secret, timestamp, body), signature)


@dataclass
class Verdict:
    action: str          # allow | hold | reject
    reasons: list[str]


def moderate(text: str, author_trust: float) -> Verdict:
    reasons = []
    for p in _INJECTION:
        if p.search(text):
            reasons.append(f"possible prompt injection (matched \"{p.search(text).group(0)}\")")
            break
    if len(URL.findall(text)) > 3:
        reasons.append("too many links")
    if author_trust < HELD_TRUST:
        reasons.append(f"author trust {author_trust:.2f} below {HELD_TRUST}")
    if reasons:
        return Verdict("hold", reasons)
    return Verdict("allow", [])


class RateLimiter:
    """Token bucket per key. In production this lives in Redis (INCR + EXPIRE)."""

    def __init__(self, capacity: int, per_seconds: float):
        self.capacity = capacity
        self.rate = capacity / per_seconds
        self.buckets: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        with self.lock:
            tokens, last = self.buckets.get(key, (self.capacity, time.monotonic()))
            now = time.monotonic()
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens < 1:
                self.buckets[key] = (tokens, now)
                return False
            self.buckets[key] = (tokens - 1, now)
            return True
