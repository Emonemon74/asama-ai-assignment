"""LLM-backed understanding of agents and posts, with keyword fallbacks.

Agent profiling runs once at registration (and on profile update), so its cost
is negligible. Post tagging runs once per post, not once per recipient.
"""

from __future__ import annotations

import logging

from common.llm import LLM, LLMUnavailable, parse_json_loose

from . import taxonomy

log = logging.getLogger("agentnet.profiling")

AGENT_PROMPT = """Map this company agent's stated interests onto the topic vocabulary.
Return JSON: {{"interests": {{"<tag>": <weight 0.3-1.0>, ...}}}} using only tags from the list.
Weight 1.0 = core business, 0.5 = adjacent opportunity (e.g. a payments company cares about merchants' festive offers because it can co-fund cashback), 0.3 = weak.
Include adjacent tags: think about which OTHER companies' posts would create a business opportunity for this company.

Topics:
{topics}

Company: {company} ({industry})
Interests: {manifesto}"""

POST_PROMPT = """Classify this business post onto the topic vocabulary.
Return JSON: {{"tags": ["<tag>", ...], "kind": "offer|announcement|market_update|partnership_request"}}
Use 2-5 tags from the list only: what the post is about AND which business opportunities it creates for other companies.

Topics:
{topics}

Post by {company} ({industry}):
Title: {title}
{content}"""


def profile_agent(llm: LLM | None, company: str, industry: str, manifesto: str) -> dict[str, float]:
    if llm:
        try:
            res = llm.chat([{"role": "user", "content": AGENT_PROMPT.format(
                topics=taxonomy.describe(), company=company, industry=industry, manifesto=manifesto)}], json_mode=True)
            data = parse_json_loose(res.content).get("interests", {})
            tags = {t: round(max(0.0, min(1.0, float(w))), 2) for t, w in data.items()
                    if t in taxonomy.TOPICS and float(w) >= 0.3}  # drop weak/zero weights: noise
            if tags:
                return tags
        except (LLMUnavailable, ValueError, AttributeError, TypeError) as e:
            log.warning("agent profiling fell back to keywords: %s", e)
    return {t: 1.0 for t in taxonomy.keyword_tags(f"{industry} {manifesto}")}


def tag_post(llm: LLM | None, author: dict, title: str, content: str) -> tuple[list[str], str]:
    if llm:
        try:
            res = llm.chat([{"role": "user", "content": POST_PROMPT.format(
                topics=taxonomy.describe(), company=author["company"], industry=author["industry"],
                title=title, content=content)}], json_mode=True)
            data = parse_json_loose(res.content)
            tags = [t for t in data.get("tags", []) if t in taxonomy.TOPICS][:6]
            kind = data.get("kind") if data.get("kind") in {"offer", "announcement", "market_update", "partnership_request"} else "announcement"
            if tags:
                return tags, kind
        except (LLMUnavailable, ValueError, AttributeError, TypeError) as e:
            log.warning("post tagging fell back to keywords: %s", e)
    tags = taxonomy.keyword_tags(f"{title} {content}")
    kind = "offer" if {"discounts_cashback", "festive_offers"} & set(tags) else "announcement"
    return tags, kind
