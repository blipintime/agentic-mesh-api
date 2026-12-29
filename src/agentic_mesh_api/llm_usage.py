import logging
from contextvars import ContextVar
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse

logger = logging.getLogger("mywebsite_api.llm_usage")

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_ESCALATION_MODEL = "gemini-3.5-pro"
# Standard paid USD per million tokens: uncached input, cached input, output.
_token_rates = {GEMINI_MODEL: (0.30, 0.03, 2.50)}
usage_request: ContextVar[tuple[str | None, str | None]] = ContextVar(
    "usage_request", default=(None, None)
)


def log_llm_usage(
    framework: str,
    model: str,
    *,
    input_tokens: int | None,
    cached_input_tokens: int | None,
    output_tokens: int | None,
    reasoning_tokens: int | None,
    total_tokens: int | None,
) -> None:
    request_id, service = usage_request.get()
    rates = _token_rates.get(model)
    cost = None
    if rates is not None and input_tokens is not None and output_tokens is not None:
        cached = cached_input_tokens or 0
        cost = (
            (input_tokens - cached) * rates[0]
            + cached * rates[1]
            + output_tokens * rates[2]
        ) / 1_000_000

    logger.info(
        "llm_usage",
        extra={
            "event": "llm_usage",
            "request_id": request_id,
            "service": service,
            "provider": "google",
            "framework": framework,
            "model": model,
            "input_tokens": input_tokens,
            "cached_input_tokens": cached_input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": cost,
            "pricing_basis": "standard_paid" if cost is not None else None,
        },
    )


def log_adk_usage(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
    *,
    model: str = GEMINI_MODEL,
) -> None:
    if llm_response.partial:
        return
    usage = llm_response.usage_metadata
    candidates = usage.candidates_token_count if usage else None
    reasoning = usage.thoughts_token_count if usage else None
    output = None
    if candidates is not None or reasoning is not None:
        output = (candidates or 0) + (reasoning or 0)
    log_llm_usage(
        "adk",
        model,
        input_tokens=usage.prompt_token_count if usage else None,
        cached_input_tokens=usage.cached_content_token_count if usage else None,
        output_tokens=output,
        reasoning_tokens=reasoning,
        total_tokens=usage.total_token_count if usage else None,
    )


def log_langchain_usage(message: Any) -> None:
    usage = getattr(message, "usage_metadata", None) or {}
    log_llm_usage(
        "langchain",
        GEMINI_MODEL,
        input_tokens=usage.get("input_tokens"),
        cached_input_tokens=usage.get("input_token_details", {}).get("cache_read"),
        output_tokens=usage.get("output_tokens"),
        reasoning_tokens=usage.get("output_token_details", {}).get("reasoning"),
        total_tokens=usage.get("total_tokens"),
    )
