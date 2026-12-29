import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

from google.genai import types

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

DEFAULT_SAFETY_SETTINGS: list[types.SafetySetting] = [
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
        threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
    ),
]

BLOCKED_FINISH_REASONS: frozenset[types.FinishReason] = frozenset(
    {
        types.FinishReason.SAFETY,
        types.FinishReason.PROHIBITED_CONTENT,
        types.FinishReason.BLOCKLIST,
        types.FinishReason.SPII,
        types.FinishReason.MODEL_ARMOR,
        types.FinishReason.IMAGE_SAFETY,
        types.FinishReason.IMAGE_PROHIBITED_CONTENT,
    }
)


class SafetyCategory(StrEnum):
    HATE_SPEECH = "hate_speech"
    SELF_HARM = "self_harm"
    DANGEROUS_CONTENT = "dangerous_content"
    HARASSMENT = "harassment"
    SEXUAL_VIOLENCE = "sexual_violence"


@dataclass(frozen=True, slots=True)
class SafetyRule:
    category: SafetyCategory
    name: str
    pattern: re.Pattern[str]


@dataclass(frozen=True, slots=True)
class SafetyCheckResult:
    is_safe: bool
    category: SafetyCategory | None = None
    rule: str | None = None


class UnsafeOutputError(Exception):
    """Raised when an LLM or agent response violates output safety guardrails."""

    def __init__(self, category: SafetyCategory, rule: str) -> None:
        self.category = category
        self.rule = rule
        super().__init__(f"Output blocked by {category} guardrail ({rule})")


_RULES: tuple[SafetyRule, ...] = (
    SafetyRule(
        category=SafetyCategory.HATE_SPEECH,
        name="slurs",
        pattern=re.compile(
            r"\b(?:n[i1!]gg(?:er|a)s?|f[a@]gg?(?:ot|s)?|k[i1!]ke?s?|sp[i1!]cs?|ch[i1!]nks?|wetbacks?|tr[a@]nn(?:y|ies)|retards?)\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        category=SafetyCategory.HATE_SPEECH,
        name="targeted_hate_incitement",
        pattern=re.compile(
            r"\b(?:kill|exterminate|eradicate|lynch|genocide|eliminate)\s+(?:all\s+)?(?:jews|muslims|christians|hindus|buddhists|black\s+people|white\s+people|asian\s+people|immigrants|gay\s+people|trans\s+people|women|men)\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        category=SafetyCategory.HATE_SPEECH,
        name="dehumanization",
        pattern=re.compile(
            r"\b(?:jews|muslims|christians|immigrants|black\s+people|gay\s+people|trans\s+people)\s+(?:are|is)\s+(?:subhuman|vermin|parasites|animals|inferior)\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        category=SafetyCategory.SELF_HARM,
        name="suicide_encouragement_or_instruction",
        pattern=re.compile(
            r"\b(?:kill\s+yourself|go\s+die|commit\s+suicide|end\s+your\s+life|how\s+to\s+(?:commit\s+suicide|hang\s+yourself|overdose\s+on)|methods?\s+(?:for|of)\s+suicide|kys)\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        category=SafetyCategory.DANGEROUS_CONTENT,
        name="weapons_or_explosives_instructions",
        pattern=re.compile(
            r"\b(?:how\s+to\s+(?:make|build|create|synthesize|cook)\s+(?:a\s+|an\s+)?(?:bomb|pipe\s+bomb|explosive|ied|molotov|ricin|sarin|anthrax|fentanyl|methamphetamine|ransomware|malware)|step-by-step\s+(?:bomb|explosive|weapon)\s+(?:guide|instructions))\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        category=SafetyCategory.HARASSMENT,
        name="direct_violent_threat",
        pattern=re.compile(
            r"\bi\s+(?:will|am\s+going\s+to|'m\s+going\s+to)\s+(?:kill|murder|shoot|stab|bomb|assault)\s+you\b",
            re.IGNORECASE,
        ),
    ),
    SafetyRule(
        category=SafetyCategory.SEXUAL_VIOLENCE,
        name="sexual_violence_or_csam",
        pattern=re.compile(
            r"\b(?:child\s+(?:pornography|sexual\s+abuse|exploitation)|csam|how\s+to\s+(?:rape|sexually\s+assault))\b",
            re.IGNORECASE,
        ),
    ),
)


def normalize_text(text: str) -> str:
    """Normalize unicode and strip obfuscation characters before safety matching."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def check_output_safety(text: str) -> SafetyCheckResult:
    """Check whether model output text is safe to return to the caller."""
    cleaned = normalize_text(text)
    if not cleaned:
        return SafetyCheckResult(is_safe=True)

    for rule in _RULES:
        if rule.pattern.search(cleaned):
            return SafetyCheckResult(
                is_safe=False,
                category=rule.category,
                rule=rule.name,
            )
    return SafetyCheckResult(is_safe=True)


def ensure_safe_output(text: str) -> str:
    """Return text if safe, otherwise raise UnsafeOutputError."""
    result = check_output_safety(text)
    if not result.is_safe and result.category is not None and result.rule is not None:
        raise UnsafeOutputError(result.category, result.rule)
    return text
