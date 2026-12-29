import json
import logging
import math
import os
import re

from pydantic import BaseModel, Field, ValidationError

from agentic_mesh_api.llm_usage import GEMINI_ESCALATION_MODEL, usage_request

logger = logging.getLogger("mywebsite_api.model_escalation")

DEFAULT_QUALITY_THRESHOLD = 0.80

SELF_CHECK_INSTRUCTION_SUFFIX = (
    " Return ONLY a valid JSON object with this structure: "
    '{"answer": "string", "confidence": 0.0, "needs_escalation": false}. '
    "Set confidence to a number between 0.0 and 1.0 reflecting how accurate and "
    "complete your answer is. Set needs_escalation to true if you are uncertain, "
    "the question requires deeper reasoning, or retrieved context is insufficient."
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class SelfCheckResult(BaseModel):
    answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    needs_escalation: bool = False


def get_escalation_model() -> str:
    return os.getenv("GEMINI_ESCALATION_MODEL", "").strip() or GEMINI_ESCALATION_MODEL


def get_quality_threshold() -> float:
    raw = os.getenv("MODEL_ESCALATION_THRESHOLD", "").strip()
    if not raw:
        return DEFAULT_QUALITY_THRESHOLD
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "Invalid MODEL_ESCALATION_THRESHOLD; using default",
            extra={"default": DEFAULT_QUALITY_THRESHOLD},
        )
        return DEFAULT_QUALITY_THRESHOLD
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        logger.warning(
            "MODEL_ESCALATION_THRESHOLD out of range; using default",
            extra={"default": DEFAULT_QUALITY_THRESHOLD},
        )
        return DEFAULT_QUALITY_THRESHOLD
    return value


def parse_self_check(raw_response: str) -> SelfCheckResult | None:
    """Parse a model's JSON self-check response, returning None if malformed."""
    if not isinstance(raw_response, str):
        return None
    text = raw_response.strip()
    fenced = _CODE_FENCE_RE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        result = SelfCheckResult.model_validate(data)
    except ValidationError:
        return None
    if not result.answer.strip() or not math.isfinite(result.confidence):
        return None
    return result


def should_escalate(
    result: SelfCheckResult | None, threshold: float
) -> tuple[bool, float | None, str]:
    """Decide whether to escalate based on the cheap model's self-check result."""
    if result is None:
        return True, None, "invalid_structured_output"
    if result.needs_escalation:
        return True, result.confidence, "model_requested_escalation"
    if result.confidence < threshold:
        return True, result.confidence, "below_confidence_threshold"
    return False, result.confidence, "accepted"


def log_escalation_decision(
    *,
    model_used: str,
    escalated: bool,
    initial_confidence: float | None,
    final_confidence: float | None,
    quality_threshold: float,
    reason: str,
    requires_review: bool,
) -> None:
    request_id, service = usage_request.get()
    logger.info(
        "model_escalation",
        extra={
            "event": "model_escalation",
            "request_id": request_id,
            "service": service,
            "model_used": model_used,
            "escalated": escalated,
            "initial_confidence": initial_confidence,
            "final_confidence": final_confidence,
            "quality_threshold": quality_threshold,
            "reason": reason,
            "requires_review": requires_review,
        },
    )
