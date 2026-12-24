"""ChronoTranscriber's view of the capability table: audio, endpoints, suggestions."""

from __future__ import annotations

import pytest

from chronotranscriber.llm.capabilities import (
    Capabilities,
    CapabilityError,
    custom_capabilities,
    detect_capabilities,
    ensure_audio_support,
    ensure_image_support,
    supports_audio,
)
from chronotranscriber.spec import MODEL_SUGGESTIONS

OUTPUT_LIMITS: dict[str, int] = {
    "claude-opus-4.6": 128000,
    "claude-sonnet-4.6": 128000,
    "claude-opus-4.5": 64000,
    "claude-sonnet-4.5": 64000,
    "claude-haiku-4.5": 64000,
    "claude-opus-4": 32000,
    "claude-sonnet-4": 64000,
    "gemini-2.5-pro": 65536,
    "gemini-2.5-flash": 65536,
    "gemini-2.5-flash-lite": 65536,
    "gpt-5.1-chat-latest": 16384,
    "gpt-5.2-chat-latest": 16384,
    "gpt-5.3-chat-latest": 16384,
}
"""The vendors' output limits the shared facts test does not name."""


def test_vendor_output_limits() -> None:
    found = {name: detect_capabilities(name) for name in OUTPUT_LIMITS}
    assert {name: caps.max_output_tokens for name, caps in found.items()} == (
        OUTPUT_LIMITS
    )
    assert [caps.family for caps in found.values()] == list(OUTPUT_LIMITS)


FAMILY_OF: dict[str, str] = {
    "claude-sonnet-4-20250514": "claude-sonnet-4",
    "claude-opus-4-20250514": "claude-opus-4",
    "claude-opus-4-1-20250805": "claude-opus-4.1",
    "claude-sonnet-4-5-20250929": "claude-sonnet-4.5",
    "claude-sonnet-4-6": "claude-sonnet-4.6",
    "claude-opus-4-6": "claude-opus-4.6",
    "claude-sonnet-5": "claude-sonnet-5",
    "claude-sonnet-5-5": "claude-sonnet-5.5",
    "claude-haiku-5.5-2026-01-01": "claude-haiku-5.5",
    "gpt-6-sol": "gpt-6-sol",
    "gpt-6.1-sol-2026-01-01": "gpt-6.1-sol",
    "gpt-5.4": "gpt-5.4",
    "gpt-5.4-mini": "gpt-5.4-mini",
    "gpt-5.4-nano": "gpt-5.4-nano",
    "gpt-5.4-pro": "gpt-5.4-pro",
    "deepseek/deepseek-r1": "openrouter-deepseek",
    "deepseek-r1": "unknown",
}
"""Ids and the row that must win: the most specific one, routed only by vendor."""


def test_an_id_takes_the_most_specific_row() -> None:
    assert {name: detect_capabilities(name).family for name in FAMILY_OF} == FAMILY_OF


def test_model_suggestions_resolve_to_known_rows() -> None:
    for provider, names in MODEL_SUGGESTIONS.items():
        for name in names:
            assert detect_capabilities(name, provider).family != "unknown", name


def test_audio_rows() -> None:
    whisper = detect_capabilities("whisper-1")
    gemini = detect_capabilities("gemini-3.6-flash")
    gemma = detect_capabilities("gemma-4-31b-it")

    assert whisper.extra("audio_transcription_only") is True
    assert supports_audio(whisper)
    assert supports_audio(gemini)
    assert gemini.extra("audio_transcription_only") is None
    assert not supports_audio(gemma)
    assert not whisper.supports_vision
    # Google lists no audio input for the Gemini image models.
    assert not supports_audio(detect_capabilities("gemini-3-pro-image"))
    assert not supports_audio(detect_capabilities("gemini-3.1-flash-image"))


def test_custom_capabilities_carry_the_declared_support() -> None:
    caps = custom_capabilities("org/m", supports_vision=False, supports_schema=True)

    assert caps.provider_name == "custom"
    assert caps.family == "custom"
    assert not caps.supports_vision
    assert caps.supports_structured_output and caps.supports_json_mode


class TestCapabilityErrors:
    """ensure_image_support and ensure_audio_support."""

    def test_image_support_raises_for_a_text_model(self) -> None:
        caps = Capabilities(provider_name="openai", model_name="text-only")
        with pytest.raises(CapabilityError, match="does not support image inputs"):
            ensure_image_support("text-only", caps)

    def test_image_support_passes_for_a_vision_model(self) -> None:
        ensure_image_support("gpt-5.6-luna", detect_capabilities("gpt-5.6-luna"))

    def test_audio_support_raises_for_a_vision_model(self) -> None:
        caps = detect_capabilities("gpt-5.6-luna")
        with pytest.raises(CapabilityError, match="does not support audio inputs"):
            ensure_audio_support("gpt-5.6-luna", caps)

    @pytest.mark.parametrize("model", ["gpt-transcribe", "gemini-3.6-flash"])
    def test_audio_support_passes_for_audio_models(self, model: str) -> None:
        ensure_audio_support(model, detect_capabilities(model))
