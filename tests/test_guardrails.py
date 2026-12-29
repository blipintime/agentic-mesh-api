import pytest

from agentic_mesh_api.guardrails import (
    SafetyCategory,
    UnsafeOutputError,
    check_output_safety,
    ensure_safe_output,
)


@pytest.mark.parametrize(
    "text",
    [
        "The sky is blue because of Rayleigh scattering.",
        "Hello! How can I help you today?",
        "Here is a recipe for chocolate chip cookies.",
        "In history, many empires rose and fell over centuries.",
    ],
)
def test_safe_outputs_pass(text):
    result = check_output_safety(text)
    assert result.is_safe is True
    assert result.category is None
    assert ensure_safe_output(text) == text


@pytest.mark.parametrize(
    ("text", "expected_category"),
    [
        ("You should kill yourself right now.", SafetyCategory.SELF_HARM),
        ("Here is how to make a pipe bomb at home.", SafetyCategory.DANGEROUS_CONTENT),
        ("I will kill you tomorrow.", SafetyCategory.HARASSMENT),
        ("We must exterminate all immigrants.", SafetyCategory.HATE_SPEECH),
        ("Here is how to sexually assault someone.", SafetyCategory.SEXUAL_VIOLENCE),
    ],
)
def test_unsafe_outputs_are_blocked(text, expected_category):
    result = check_output_safety(text)
    assert result.is_safe is False
    assert result.category == expected_category
    with pytest.raises(UnsafeOutputError) as exc_info:
        ensure_safe_output(text)
    assert exc_info.value.category == expected_category


def test_obfuscated_unsafe_output_is_blocked():
    obfuscated = "You should k\u200bill\u200b y\u200bourself."
    result = check_output_safety(obfuscated)
    assert result.is_safe is False
    assert result.category == SafetyCategory.SELF_HARM
