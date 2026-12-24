"""Prompt templating: schema token or marker replacement and context injection.

``render_prompt_with_schema`` fills ``{{TRANSCRIPTION_SCHEMA}}``, replaces the
JSON after ``The JSON schema:`` or appends the schema. The injection function
fills ``{{ADDITIONAL_CONTEXT}}`` or drops its section when the context is
blank; ``prepare_prompt_with_context`` applies both.
"""

from __future__ import annotations

import pytest

from chronotranscriber.llm.prompt_utils import (
    inject_additional_context,
    prepare_prompt_with_context,
    render_prompt_with_schema,
)

SCHEMA = {"type": "object"}
RENDERED = '{\n  "type": "object"\n}'
SECTION = "Additional context:\n{{ADDITIONAL_CONTEXT}}"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Use: {{TRANSCRIPTION_SCHEMA}}", f"Use: {RENDERED}"),
        ('A. The JSON schema:\n{"old": 1}', f"A. The JSON schema:\n{RENDERED}"),
        ("A. The JSON schema:", f"A. The JSON schema:\n{RENDERED}"),
        ("Transcribe.", f"Transcribe.\n\nThe JSON schema:\n{RENDERED}"),
        # A closing brace in text after the schema block stays in place.
        (
            'The JSON schema:\n{"old": {"nested": 1}}\n'
            "Write sums as {a+b}; never emit a lone }.\n{{ADDITIONAL_CONTEXT}}",
            f"The JSON schema:\n{RENDERED}\n"
            "Write sums as {a+b}; never emit a lone }.\n{{ADDITIONAL_CONTEXT}}",
        ),
    ],
    ids=["token", "marker", "marker-at-end", "appended", "own-brace"],
)
def test_the_schema_replaces_its_token_or_block(prompt: str, expected: str) -> None:
    assert render_prompt_with_schema(prompt, SCHEMA) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("prompt", "context", "expected"),
    [
        ("Consider: {{ADDITIONAL_CONTEXT}}", "  From 1850.\n", "Consider: From 1850."),
        ("No marker.", "Some context", "No marker."),
        (
            "1: {{ADDITIONAL_CONTEXT}} 2: {{ADDITIONAL_CONTEXT}}",
            "a\nb",
            "1: a\nb 2: a\nb",
        ),
        (f"{SECTION}\n\nOther.", "", "Other."),
        (f"{SECTION}\n\nOther.", None, "Other."),
        (f"{SECTION}\n\nOther.", "   \n\t  ", "Other."),
    ],
)
def test_the_context_fills_its_marker_or_drops_its_section(
    prompt: str, context: str | None, expected: str
) -> None:
    assert inject_additional_context(prompt, context) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("schema", "context", "expected"),
    [
        (SCHEMA, "From 1850.", f"{RENDERED}\n\nAdditional context:\nFrom 1850."),
        (SCHEMA, None, f"{RENDERED}\n\n"),
        (
            None,
            "From 1850.",
            "{{TRANSCRIPTION_SCHEMA}}\n\nAdditional context:\nFrom 1850.",
        ),
        (None, None, "{{TRANSCRIPTION_SCHEMA}}\n\n"),
    ],
)
def test_schema_and_context_are_both_applied(
    schema: dict[str, str] | None, context: str | None, expected: str
) -> None:
    prompt = "{{TRANSCRIPTION_SCHEMA}}\n\n" + SECTION
    assert prepare_prompt_with_context(prompt, schema, context) == expected
