"""Fixtures and builders of the ChronoTranscriber tests.

``tests/common/harness.py`` isolates the session and every test; the autouse
``_hermetic`` fixture installs it.
"""

from __future__ import annotations

import dataclasses
import wave
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import pytest

from chronotranscriber.common.testing import WriteGuard
from chronotranscriber.settings import Settings
from chronotranscriber.spec import RunSpec, resolve_spec
from tests.common.harness import Harness, commit_without_the_disk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HARNESS = Harness("chronotranscriber")


__all__ = [
    "HARNESS",
    "PROJECT_ROOT",
    "StubAudioBackend",
    "WriteGuard",
    "make_job",
    "make_settings",
    "make_spec",
]


# =============================================================================
# Settings and spec builders
# =============================================================================


def make_spec(input_path: Path | str = "doc.pdf", **flags: Any) -> RunSpec:
    """Return a transcribe spec from option values keyed by option name.

    Without ``files`` or ``select`` the spec takes every item (``--all``), as
    a folder with several items needs a selection.
    """
    if not {"files", "select", "all"} & set(flags):
        flags["all"] = True
    return resolve_spec({"input": Path(input_path), **flags}).spec


def make_settings(**changes: Any) -> Settings:
    """Return the code-default settings with *changes* applied."""
    return dataclasses.replace(Settings(), **changes)


def make_job(
    spec: RunSpec,
    *,
    output_dir: Path | None,
    input_root: Path,
    settings: Settings | None = None,
    events: Any = None,
    **changes: Any,
) -> Any:
    """Return the method job of *spec*; *changes* set further job fields."""
    from chronotranscriber.events import NullEvents
    from chronotranscriber.llm.caller import CallEnv
    from chronotranscriber.methods import Job

    values = settings if settings is not None else Settings()
    return Job(
        spec=spec,
        settings=values,
        events=events if events is not None else NullEvents(),
        env=CallEnv.create(values),
        output_dir=output_dir,
        input_root=input_root,
        **changes,
    )


# =============================================================================
# Per-test isolation (autouse)
# =============================================================================


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    """Isolate the session from the machine it runs on."""
    HARNESS.configure(config)


def pytest_unconfigure(config: pytest.Config) -> None:
    """Restore the environment changed in ``pytest_configure``."""
    HARNESS.unconfigure()


@pytest.fixture(autouse=True)
def _hermetic(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[WriteGuard]:
    """Isolate the test and fail it when it writes outside the temp folder."""
    with HARNESS.isolate(
        tmp_path, tmp_path_factory.getbasetemp(), monkeypatch
    ) as guard:
        yield guard


@pytest.fixture(autouse=True)
def _fast_commits(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skip the disk in commits; ``tests/common`` tests the real settings."""
    if "common" not in request.path.parts:
        commit_without_the_disk(monkeypatch)


@pytest.fixture
def write_guard(_hermetic: WriteGuard) -> WriteGuard:
    """Return the write guard so a test can consume expected violations."""
    return _hermetic


# =============================================================================
# Audio Fixtures
# =============================================================================


@pytest.fixture
def sample_audio_file(tmp_path: Path) -> Path:
    """Create a small, real WAV file (0.5 s of silence, 16 kHz mono 16-bit)."""
    audio_path = tmp_path / "sample_recording.wav"
    frames = 8000  # 0.5 s at 16 kHz
    with wave.open(str(audio_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * frames)
    return audio_path


class StubAudioBackend:
    """Minimal :class:`~chronotranscriber.methods.audio_api.AudioBackend` stub.

    Satisfies the backend protocol with canned responses: each call pops the
    next entry from ``responses`` (an ``Exception`` instance is raised instead
    of returned) and falls back to ``default_response`` once the queue is
    empty. Every payload it saw is recorded on ``calls``.
    """

    def __init__(
        self,
        responses: list[Any] | None = None,
        *,
        provider_name: str = "stub",
        model: str = "stub-audio-model",
        default_response: dict[str, Any] | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.model = model
        self.responses: list[Any] = list(responses or [])
        self.default_response: dict[str, Any] = default_response or {
            "output_text": "stub transcript",
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "metadata": {"provider": provider_name, "model": model},
        }
        self.calls: list[Any] = []
        self.closed = False

    async def transcribe_audio_chunk(self, payload: Any) -> dict[str, Any]:
        """Return (or raise) the next canned response for *payload*."""
        self.calls.append(payload)
        item = self.responses.pop(0) if self.responses else self.default_response
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self) -> None:
        """Record that the backend was disposed."""
        self.closed = True


@pytest.fixture
def mock_audio_backend() -> StubAudioBackend:
    """Provide a configurable :class:`StubAudioBackend` instance."""
    return StubAudioBackend()


# =============================================================================
# Temporary Directory Fixtures
# =============================================================================


@pytest.fixture
def temp_dir(tmp_path: Path) -> Generator[Path]:
    """Return a directory under ``tmp_path`` for test outputs."""
    out_dir = tmp_path / "temp_dir"
    out_dir.mkdir()
    yield out_dir
