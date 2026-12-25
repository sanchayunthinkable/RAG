"""Thin wrapper around the Anthropic SDK for JSON-schema-constrained calls."""
from __future__ import annotations

import json
from functools import lru_cache

import anthropic

from .config import Settings


class LLMRefusal(Exception):
    pass


@lru_cache(maxsize=1)
def client() -> anthropic.Anthropic:
    # Credentials resolve from ANTHROPIC_API_KEY or an `ant auth login` profile.
    return anthropic.Anthropic()


def structured_call(
    settings: Settings,
    *,
    system: str,
    user: str,
    schema: dict,
    model: str | None = None,
    max_tokens: int = 16000,
) -> tuple[dict, dict]:
    """Returns (parsed_json, usage_info). Raises LLMRefusal if the model (and fallback) declined."""
    kwargs = dict(
        model=model or settings.llm_model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={
            "effort": settings.llm_effort,
            "format": {"type": "json_schema", "schema": schema},
        },
    )
    if settings.llm_fallbacks:
        resp = client().beta.messages.create(
            **kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
        )
    else:
        resp = client().messages.create(**kwargs)

    if resp.stop_reason == "refusal":
        cat = getattr(resp.stop_details, "category", None) if resp.stop_details else None
        raise LLMRefusal(f"model declined (category={cat})")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("LLM output truncated at max_tokens")
    text = next(b.text for b in resp.content if b.type == "text")
    usage = {
        "model": resp.model,
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
        "request_id": resp._request_id,
    }
    return json.loads(text), usage
