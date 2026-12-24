"""Text extraction from model answers in chronotranscriber.llm.response_parsing.

``extract_transcribed_text`` turns a provider response dict into page text, a
flag placeholder or the error placeholder. Without structured outputs a model
may answer in prose, wrap its JSON in fences, concatenate objects or bend the
schema; each shape yields text or a placeholder, never an exception. The
helpers cover placeholder detection, page lines, fence stripping, JSON
isolation and bounded-time salvage of pathological input.
"""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from chronotranscriber.llm.response_parsing import (
    _salvage_last_json_object,
    _strip_code_fences,
    _try_parse_json,
    detect_transcription_cause,
    extract_transcribed_text,
    format_page_line,
    normalize_llm_text,
)

ERROR = "[transcription error]"
NO_TEXT = "[No transcribable text]"
NOT_POSSIBLE = "[Transcription not possible]"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "cause"),
    [
        (ERROR, "api_error"),
        ("[transcription error: page.png]", "api_error"),
        ("page.png: [TRANSCRIPTION ERROR]", "api_error"),
        (NO_TEXT, "no_text"),
        ("[no transcribable text]", "no_text"),
        (NOT_POSSIBLE, "not_possible"),
        ("[transcription not possible]", "not_possible"),
        ("This is normal transcription text.", "ok"),
        ("", "ok"),
        (None, "ok"),
    ],
)
def test_the_cause_of_a_page_text(text: str, cause: str) -> None:
    assert detect_transcription_cause(text) == cause


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "number", "image", "line"),
    [
        (ERROR, 5, None, f"Page 5: {ERROR}"),
        (NO_TEXT, None, None, f"[unknown image]: {NO_TEXT}"),
        (
            "[transcription error: test.png]",
            1,
            "test.png",
            "test.png: [transcription error: test.png]",
        ),
        ("Normal text.", 1, "page.png", "Normal text."),
    ],
)
def test_only_a_placeholder_line_names_its_page(
    text: str, number: int | None, image: str | None, line: str
) -> None:
    assert format_page_line(text, page_number=number, image_name=image) == line


def _page(text: str | None, **flags: bool) -> dict[str, Any]:
    """Return a schema answer with *text* and the raised *flags*."""
    return {
        "transcription": text,
        "no_transcribable_text": False,
        "transcription_not_possible": False,
        **flags,
    }


def _output_list(answer: dict[str, Any]) -> dict[str, Any]:
    content = [{"type": "text", "text": json.dumps(answer)}]
    return {"output": [{"type": "message", "content": content}]}


OLD_ANSWER = {"image_analysis": "Single column.", **_page("Old text")}
"""An answer stored under an earlier schema, which had one more field."""


@pytest.mark.unit
@pytest.mark.parametrize(
    ("response", "text"),
    [
        (_page("The text."), "The text."),
        # A null transcription yields "" rather than the string "None".
        (_page(None), ""),
        ({"output_text": json.dumps(_page(None))}, ""),
        (_page("", no_transcribable_text=True), NO_TEXT),
        (_page("", transcription_not_possible=True), NOT_POSSIBLE),
        (
            _page("", no_transcribable_text=True, transcription_not_possible=True),
            NO_TEXT,
        ),
        ({"output_text": json.dumps(_page("API text"))}, "API text"),
        (_output_list(_page("List text")), "List text"),
        (OLD_ANSWER, "Old text"),
        ({"output_text": json.dumps(OLD_ANSWER)}, "Old text"),
        ({"choices": [{"message": {"content": '{"transcription": "x"}'}}]}, ERROR),
        ({"unknown_field": "value"}, ERROR),
        ({"transcription": ["Line one", "Line two"]}, "['Line one', 'Line two']"),
    ],
)
def test_the_text_of_a_response(response: dict[str, Any], text: str) -> None:
    assert extract_transcribed_text(response) == text


@pytest.mark.unit
def test_an_error_response_is_logged_and_becomes_the_placeholder(
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = {"output_text": "", "error": "Connection error."}
    with caplog.at_level("WARNING", logger="chronotranscriber.llm.response_parsing"):
        assert extract_transcribed_text(data, "page_001.jpg") == ERROR
    assert "Connection error." in caplog.text


class TestSalvageLastJsonObject:
    """_salvage_last_json_object and _try_parse_json on pathological input.

    Many unbalanced or deeply nested braces degrade to None in bounded time
    instead of backtracking quadratically or raising RecursionError.
    """

    @pytest.mark.unit
    def test_salvages_last_of_concatenated_objects(self) -> None:
        """Ordinary behavior is preserved: the last valid object wins."""
        text = '{"transcription": "first"}{"transcription": "second"}'
        obj = _salvage_last_json_object(text)
        assert obj is not None
        assert obj["transcription"] == "second"

    @pytest.mark.unit
    def test_salvages_trailing_object_after_prose(self) -> None:
        text = 'garbage {oops not json} tail {"transcription": "ok"}'
        obj = _salvage_last_json_object(text)
        assert obj is not None
        assert obj["transcription"] == "ok"

    @pytest.mark.unit
    def test_no_closing_brace_returns_none(self) -> None:
        assert _salvage_last_json_object("{" * 5000) is None

    @pytest.mark.unit
    def test_empty_returns_none(self) -> None:
        assert _salvage_last_json_object("") is None

    @pytest.mark.unit
    def test_try_parse_json_deeply_nested_returns_none(self) -> None:
        """A deeply nested valid-JSON string must not raise RecursionError."""
        depth = 6000
        deep = '{"a":' * depth + "1" + "}" * depth
        # Must not crash. On CPython 3.13 the C scanner exhausts its recursion
        # budget at this depth and the helper degrades to None; on 3.14+ the
        # adaptive recursion limit parses the document, so a dict is equally
        # acceptable.
        result = _try_parse_json(deep)
        assert result is None or isinstance(result, dict)

    @pytest.mark.unit
    def test_thousands_of_unbalanced_braces_degrade_fast(self) -> None:
        """Thousands of unbalanced braces return the fallback in bounded time."""
        text = '{"a":' * 6000 + "}"
        start = time.perf_counter()
        result = _salvage_last_json_object(text)
        elapsed = time.perf_counter() - start
        assert result is None
        assert elapsed < 5.0

    @pytest.mark.unit
    def test_deeply_nested_balanced_braces_no_crash(self) -> None:
        """Deeply nested balanced braces salvage to None without crashing."""
        depth = 6000
        text = '{"a":' * depth + "1" + "}" * depth
        start = time.perf_counter()
        result = _salvage_last_json_object(text)
        elapsed = time.perf_counter() - start
        # Bounded backtracking never reaches the (over-deep) outermost object.
        assert result is None
        assert elapsed < 5.0

    @pytest.mark.unit
    def test_extract_transcribed_text_pathological_content_no_crash(self) -> None:
        """The public extractor degrades to a placeholder on pathological JSON."""
        data = {"output_text": "{" * 6000}
        result = extract_transcribed_text(data, "page.png")
        # No exception; a string result is returned (fallback path).
        assert isinstance(result, str)


class TestStripCodeFences:
    """Tests for _strip_code_fences helper."""

    @pytest.mark.unit
    @pytest.mark.parametrize("opening", ["```json", "```"])
    def test_leading_code_fence_stripped(self, opening: str) -> None:
        text = opening + '\n{"transcription": "hello"}\n```'
        assert _strip_code_fences(text) == '{"transcription": "hello"}'

    @pytest.mark.unit
    def test_no_fence_returns_unchanged(self) -> None:
        text = '{"transcription": "hello"}'
        assert _strip_code_fences(text) == text

    @pytest.mark.unit
    def test_multiple_fences_returns_last(self) -> None:
        text = '```\nthinking...\n```\n```json\n{"transcription": "real"}\n```'
        assert _strip_code_fences(text) == '{"transcription": "real"}'

    @pytest.mark.unit
    def test_fence_with_leading_prose_passes_through(self) -> None:
        # A response that does not START with a fence must pass through
        # unchanged: stripping would discard the surrounding text. JSON
        # extraction for prose-wrapped fenced JSON is handled downstream by
        # normalize_llm_text's brace isolation (covered below).
        text = 'Here is the result:\n```json\n{"transcription": "hello"}\n```\nDone!'
        assert _strip_code_fences(text) == text

    @pytest.mark.unit
    def test_plain_text_with_embedded_fence_preserved(self) -> None:
        # A plain-text transcription that contains a fenced block (e.g.
        # tabular content) is not reduced to the fence content.
        text = "Chapter I opens here.\n```\ncol1 col2\n```\nProse continues."
        assert _strip_code_fences(text) == text

    @pytest.mark.unit
    def test_fully_wrapped_json_with_inner_fence_keeps_inner(self) -> None:
        # A JSON answer fully wrapped in ```json ... ``` whose transcription
        # string contains a fenced block loses only the outermost fence.
        text = (
            "```json\n"
            '{"transcription": "Here is code:\n'
            "```python\n"
            "x = 1\n"
            "```\n"
            'done"}\n'
            "```"
        )
        result = _strip_code_fences(text)
        assert result.startswith("{")
        assert result.endswith("}")
        assert "```python" in result
        assert "x = 1" in result
        assert result != 'done"}'


PLAIN = "The text on this page reads: Lorem ipsum"
FENCED_PROSE = "Chapter I opens here.\n```\ncol1 col2\n```\nProse continues."
HELLO = '{"transcription": "hello"}'


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "normalized"),
    [
        (HELLO, HELLO),
        (f"```json\n{HELLO}\n```", HELLO),
        # JSON wrapped in prose plus a fence is isolated by the brace scan.
        (f"Here is the result:\n```json\n{HELLO}\n```\nDone!", HELLO),
        (f"Here is the transcription:\n{HELLO}\nI hope this helps!", HELLO),
        (FENCED_PROSE, FENCED_PROSE),
        (PLAIN, PLAIN),
        ("", ""),
        ("   \n\t  ", ""),
    ],
)
def test_the_json_of_an_answer_is_isolated(text: str, normalized: str) -> None:
    assert normalize_llm_text(text) == normalized


@pytest.mark.unit
@pytest.mark.parametrize(
    ("answer", "text"),
    [
        (f"```json\n{json.dumps(_page('fenced text'))}\n```", "fenced text"),
        (f"Here it is:\n{json.dumps(_page('kept'))}\nI hope this helps!", "kept"),
        (PLAIN, PLAIN),
        (
            f"```json\n{json.dumps(_page(None, no_transcribable_text=True))}\n```",
            NO_TEXT,
        ),
        ('{"transcription": ["Line one", "Line two"]}', "['Line one', 'Line two']"),
        ('["Line one", "Line two"]', '["Line one", "Line two"]'),
        ('{"text": "Line one"}', '{"text": "Line one"}'),
        ('```json\n{not json}\n```\n{"transcription": "kept"}', "kept"),
        ('{"transcription": "cut off mid', '{"transcription": "cut off mid'),
        (
            '{"transcription": null, "transcription_not_possible": true}',
            NOT_POSSIBLE,
        ),
        (
            "The page is blank.\n```json\n"
            '{"transcription": "", "no_transcribable_text": true}\n```',
            NO_TEXT,
        ),
    ],
)
def test_an_answer_that_bends_the_schema_still_yields_text(
    answer: str, text: str
) -> None:
    assert extract_transcribed_text({"output_text": answer}, "p.jpg") == text
