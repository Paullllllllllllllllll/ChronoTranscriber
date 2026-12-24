"""Tests for the FFmpeg runtime of the audio source.

Every subprocess call is mocked: the suite never requires a real ffmpeg or
ffprobe binary on PATH.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import pytest

from chronotranscriber.sources.audio import ffmpeg as ffmpeg_runtime
from chronotranscriber.sources.audio.ffmpeg import (
    _encoder_args,
    configure_ffmpeg_executables,
    cut_segment,
    get_ffmpeg_command,
    get_ffprobe_command,
    is_ffmpeg_available,
    is_ffprobe_available,
    probe_duration_seconds,
)


@pytest.fixture(autouse=True)
def _reset_ffmpeg_module_state() -> Generator[None]:
    """Clear the configured paths and the availability cache around each test."""
    configure_ffmpeg_executables()
    yield
    configure_ffmpeg_executables()


class _Completed:
    """Stand-in for ``subprocess.CompletedProcess`` with byte streams."""

    def __init__(
        self, returncode: int = 0, stdout: bytes = b"", stderr: bytes = b""
    ) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _record_run(
    monkeypatch: pytest.MonkeyPatch,
    results: list[_Completed] | _Completed,
) -> list[dict[str, Any]]:
    """Patch ``subprocess.run`` in the module and record every invocation."""
    queue = list(results) if isinstance(results, list) else [results]
    calls: list[dict[str, Any]] = []

    def _run(argv: Any, **kwargs: Any) -> _Completed:
        calls.append({"argv": argv, "kwargs": kwargs})
        return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(ffmpeg_runtime.subprocess, "run", _run)
    return calls


@pytest.mark.unit
class TestExecutableConfiguration:
    def test_configured_paths_override_the_defaults(self, tmp_path: Path) -> None:
        ffmpeg = tmp_path / "ffmpeg.exe"
        ffprobe = tmp_path / "ffprobe.exe"
        ffmpeg.write_text("x", encoding="utf-8")
        ffprobe.write_text("x", encoding="utf-8")
        configure_ffmpeg_executables(str(ffmpeg), str(ffprobe))
        assert get_ffmpeg_command() == str(ffmpeg)
        assert get_ffprobe_command() == str(ffprobe)

    def test_whitespace_only_paths_fall_back_to_path_lookups(self) -> None:
        configure_ffmpeg_executables("   ", "\t")
        assert get_ffmpeg_command() == "ffmpeg"
        assert get_ffprobe_command() == "ffprobe"

    def test_nonexistent_configured_path_warns_but_is_still_used(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        missing = tmp_path / "nowhere" / "ffmpeg.exe"
        with caplog.at_level("WARNING"):
            configure_ffmpeg_executables(str(missing))
        assert get_ffmpeg_command() == str(missing)
        assert "does not exist" in caplog.text


@pytest.mark.unit
class TestAvailabilityCaching:
    @pytest.mark.parametrize(
        ("is_available", "command", "found"),
        [
            (is_ffmpeg_available, "ffmpeg", True),
            (is_ffprobe_available, "ffprobe", False),
        ],
    )
    def test_availability_is_probed_once(
        self,
        monkeypatch: pytest.MonkeyPatch,
        is_available: Callable[[], bool],
        command: str,
        found: bool,
    ) -> None:
        calls: list[str] = []

        def _probe(probed: str) -> bool:
            calls.append(probed)
            return found

        monkeypatch.setattr(ffmpeg_runtime, "_probe_executable", _probe)
        assert is_available() is found
        assert is_available() is found
        assert calls == [command]

    def test_reconfiguring_invalidates_the_cache(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls: list[str] = []

        def _probe(command: str) -> bool:
            calls.append(command)
            return True

        monkeypatch.setattr(ffmpeg_runtime, "_probe_executable", _probe)
        assert is_ffmpeg_available() is True

        override = tmp_path / "ffmpeg.exe"
        override.write_text("x", encoding="utf-8")
        configure_ffmpeg_executables(str(override))

        assert is_ffmpeg_available() is True
        assert calls == ["ffmpeg", str(override)]

    def test_probe_executable_runs_a_version_check_without_a_shell(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        exe = tmp_path / "ffmpeg.exe"
        exe.write_text("x", encoding="utf-8")
        configure_ffmpeg_executables(str(exe))
        calls = _record_run(monkeypatch, _Completed(returncode=0))

        assert is_ffmpeg_available() is True
        assert calls[0]["argv"] == [str(exe), "-version"]
        assert "shell" not in calls[0]["kwargs"]

    @pytest.mark.parametrize(
        "error",
        [
            OSError("cannot execute"),
            subprocess.TimeoutExpired(cmd="ffmpeg", timeout=30),
        ],
        ids=["oserror", "timeout"],
    )
    def test_probe_executable_reports_unavailable_on_failure(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
    ) -> None:
        exe = tmp_path / "ffmpeg.exe"
        exe.write_text("x", encoding="utf-8")
        configure_ffmpeg_executables(str(exe))

        def _run(argv: Any, **kwargs: Any) -> Any:
            raise error

        monkeypatch.setattr(ffmpeg_runtime.subprocess, "run", _run)
        assert is_ffmpeg_available() is False

    def test_missing_binary_on_path_short_circuits_the_probe(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ffmpeg_runtime.shutil, "which", lambda _cmd: None)
        calls = _record_run(monkeypatch, _Completed(returncode=0))
        assert is_ffmpeg_available() is False
        assert calls == []


@pytest.mark.unit
class TestProbeDurationSeconds:
    @pytest.fixture
    def audio(self, tmp_path: Path) -> Path:
        path = tmp_path / "rec.wav"
        path.write_bytes(b"RIFF")
        return path

    def test_ffprobe_json_is_parsed(
        self, monkeypatch: pytest.MonkeyPatch, audio: Path
    ) -> None:
        monkeypatch.setattr(ffmpeg_runtime, "is_ffprobe_available", lambda: True)
        payload = json.dumps({"format": {"duration": "3601.25"}}).encode()
        calls = _record_run(monkeypatch, _Completed(returncode=0, stdout=payload))

        assert probe_duration_seconds(audio) == pytest.approx(3601.25)
        argv = calls[0]["argv"]
        assert argv[0] == "ffprobe"
        assert "format=duration" in argv
        assert str(audio) in argv

    def test_ffprobe_is_preferred_and_ffmpeg_is_not_invoked(
        self, monkeypatch: pytest.MonkeyPatch, audio: Path
    ) -> None:
        monkeypatch.setattr(ffmpeg_runtime, "is_ffprobe_available", lambda: True)
        monkeypatch.setattr(
            ffmpeg_runtime,
            "is_ffmpeg_available",
            lambda: pytest.fail("ffmpeg fallback must not run"),
        )
        payload = json.dumps({"format": {"duration": "12.0"}}).encode()
        _record_run(monkeypatch, _Completed(returncode=0, stdout=payload))
        assert probe_duration_seconds(audio) == pytest.approx(12.0)

    def test_falls_back_to_ffmpeg_stderr_when_ffprobe_is_absent(
        self, monkeypatch: pytest.MonkeyPatch, audio: Path
    ) -> None:
        monkeypatch.setattr(ffmpeg_runtime, "is_ffprobe_available", lambda: False)
        monkeypatch.setattr(ffmpeg_runtime, "is_ffmpeg_available", lambda: True)
        stderr = b"  Duration: 01:02:03.50, start: 0.000000, bitrate: 128 kb/s\n"
        calls = _record_run(monkeypatch, _Completed(returncode=1, stderr=stderr))

        assert probe_duration_seconds(audio) == pytest.approx(3723.5)
        assert "-nostdin" in calls[0]["argv"]

    @pytest.mark.parametrize(
        ("failed_probe", "fallback_stderr", "expected"),
        [
            (_Completed(returncode=1), b"Duration: 00:00:30.00, start: 0", 30.0),
            (
                _Completed(returncode=0, stdout=b"not json"),
                b"Duration: 00:01:00.00, start: 0",
                60.0,
            ),
        ],
        ids=["non-zero-exit", "unparseable-json"],
    )
    def test_falls_back_to_ffmpeg_when_the_ffprobe_result_is_unusable(
        self,
        monkeypatch: pytest.MonkeyPatch,
        audio: Path,
        failed_probe: _Completed,
        fallback_stderr: bytes,
        expected: float,
    ) -> None:
        monkeypatch.setattr(ffmpeg_runtime, "is_ffprobe_available", lambda: True)
        monkeypatch.setattr(ffmpeg_runtime, "is_ffmpeg_available", lambda: True)
        results = [failed_probe, _Completed(returncode=0, stderr=fallback_stderr)]
        _record_run(monkeypatch, results)
        assert probe_duration_seconds(audio) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "document",
        [{"format": {"duration": "0"}}, {"format": {}}],
        ids=["zero-duration", "missing-duration-key"],
    )
    def test_an_unusable_duration_is_treated_as_unknown(
        self, monkeypatch: pytest.MonkeyPatch, audio: Path, document: dict[str, Any]
    ) -> None:
        monkeypatch.setattr(ffmpeg_runtime, "is_ffprobe_available", lambda: True)
        monkeypatch.setattr(ffmpeg_runtime, "is_ffmpeg_available", lambda: False)
        payload = json.dumps(document).encode()
        _record_run(monkeypatch, _Completed(returncode=0, stdout=payload))
        assert probe_duration_seconds(audio) is None

    def test_returns_none_when_neither_binary_is_available(
        self, monkeypatch: pytest.MonkeyPatch, audio: Path
    ) -> None:
        monkeypatch.setattr(ffmpeg_runtime, "is_ffprobe_available", lambda: False)
        monkeypatch.setattr(ffmpeg_runtime, "is_ffmpeg_available", lambda: False)
        calls = _record_run(monkeypatch, _Completed(returncode=0))
        assert probe_duration_seconds(audio) is None
        assert calls == []

    def test_returns_none_when_both_probes_fail(
        self, monkeypatch: pytest.MonkeyPatch, audio: Path
    ) -> None:
        monkeypatch.setattr(ffmpeg_runtime, "is_ffprobe_available", lambda: True)
        monkeypatch.setattr(ffmpeg_runtime, "is_ffmpeg_available", lambda: True)
        results = [
            _Completed(returncode=1),
            _Completed(returncode=1, stderr=b"Invalid data found"),
        ]
        _record_run(monkeypatch, results)
        assert probe_duration_seconds(audio) is None

    def test_returns_none_when_the_probe_subprocess_raises(
        self, monkeypatch: pytest.MonkeyPatch, audio: Path
    ) -> None:
        monkeypatch.setattr(ffmpeg_runtime, "is_ffprobe_available", lambda: True)
        monkeypatch.setattr(ffmpeg_runtime, "is_ffmpeg_available", lambda: False)

        def _run(argv: Any, **kwargs: Any) -> Any:
            raise OSError("no such binary")

        monkeypatch.setattr(ffmpeg_runtime.subprocess, "run", _run)
        assert probe_duration_seconds(audio) is None


@pytest.mark.unit
class TestEncoderArgs:
    def test_unknown_format_warns_and_falls_back_to_mp3(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING"):
            args = _encoder_args("opus", True, 16000)
        assert "libmp3lame" in args
        assert "Unknown chunk_format" in caplog.text


def _cut(src: Path, dst: Path, **changes: Any) -> None:
    """Cut the whole of *src* to mono MP3 at 16 kHz, with *changes*."""
    options: dict[str, Any] = {
        "start": 0.0,
        "duration": None,
        "chunk_format": "mp3",
        "mono": True,
        "sample_rate": 16000,
    }
    cut_segment(src, dst, **{**options, **changes})


@pytest.mark.unit
class TestCutSegment:
    @pytest.fixture
    def paths(self, tmp_path: Path) -> tuple[Path, Path]:
        src = tmp_path / "rec.wav"
        src.write_bytes(b"RIFF")
        return src, tmp_path / "out" / "rec_chunk_0001.mp3"

    @pytest.fixture(autouse=True)
    def _ffmpeg_present(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ffmpeg_runtime, "is_ffmpeg_available", lambda: True)

    def test_raises_when_ffmpeg_is_unavailable(
        self, monkeypatch: pytest.MonkeyPatch, paths: tuple[Path, Path]
    ) -> None:
        monkeypatch.setattr(ffmpeg_runtime, "is_ffmpeg_available", lambda: False)
        with pytest.raises(RuntimeError, match="FFmpeg is required"):
            _cut(*paths)

    def test_a_segment_seeks_the_input_and_keeps_the_first_audio_track(
        self, monkeypatch: pytest.MonkeyPatch, paths: tuple[Path, Path]
    ) -> None:
        src, dst = paths
        calls = _record_run(monkeypatch, _Completed(returncode=0))

        _cut(src, dst, start=600.0, duration=300.0)
        _cut(src, dst)

        argv = calls[0]["argv"]
        assert isinstance(argv, list)
        assert calls[0]["kwargs"].get("shell") in (None, False)
        assert "-nostdin" in argv and "-vn" in argv
        assert argv.index("-ss") < argv.index("-i")
        assert argv[argv.index("-ss") + 1] == "600.000"
        assert argv[argv.index("-t") + 1] == "300.000"
        assert argv[argv.index("-i") + 1] == str(src)
        assert argv[argv.index("-map") + 1] == "0:a:0"
        assert "-t" not in calls[1]["argv"]
        assert dst.parent.is_dir()

    @pytest.mark.parametrize(
        ("options", "suffix", "encoder"),
        [
            (
                {},
                ".mp3",
                ["-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-q:a", "4"],
            ),
            (
                {"mono": False, "sample_rate": 44100},
                ".mp3",
                ["-ar", "44100", "-c:a", "libmp3lame", "-q:a", "4"],
            ),
            # wav16 is emitted mono regardless of the mono flag.
            (
                {"chunk_format": "wav16", "mono": False},
                ".wav",
                ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"],
            ),
            ({"chunk_format": "copy"}, ".m4a", ["-c:a", "copy"]),
        ],
        ids=["mp3-mono", "mp3-stereo", "wav16", "copy"],
    )
    def test_the_encoder_flags_follow_the_format(
        self,
        monkeypatch: pytest.MonkeyPatch,
        paths: tuple[Path, Path],
        options: dict[str, Any],
        suffix: str,
        encoder: list[str],
    ) -> None:
        src, dst = paths[0], paths[1].with_suffix(suffix)
        calls = _record_run(monkeypatch, _Completed(returncode=0))
        _cut(src, dst, **options)
        argv = calls[0]["argv"]
        assert argv[argv.index("0:a:0") + 1 :] == [*encoder, str(dst)]

    def test_a_failed_cut_raises_with_a_bounded_stderr_tail(
        self, monkeypatch: pytest.MonkeyPatch, paths: tuple[Path, Path]
    ) -> None:
        stderr = b"E" * 5000 + b"Invalid argument: bogus codec"
        _record_run(monkeypatch, _Completed(returncode=1, stderr=stderr))
        with pytest.raises(RuntimeError) as excinfo:
            _cut(*paths)
        message = str(excinfo.value)
        assert "exit 1" in message
        assert "Invalid argument: bogus codec" in message
        assert paths[0].name in message
        assert len(message) < 1500

    def test_subprocess_failure_is_wrapped_in_a_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch, paths: tuple[Path, Path]
    ) -> None:
        def _run(argv: Any, **kwargs: Any) -> Any:
            raise OSError("exec format error")

        monkeypatch.setattr(ffmpeg_runtime.subprocess, "run", _run)
        with pytest.raises(RuntimeError, match="Could not run ffmpeg"):
            _cut(*paths)

    def test_configured_executable_is_used_as_argv_zero(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, paths: tuple[Path, Path]
    ) -> None:
        exe = tmp_path / "custom-ffmpeg.exe"
        exe.write_text("x", encoding="utf-8")
        configure_ffmpeg_executables(str(exe))
        calls = _record_run(monkeypatch, _Completed(returncode=0))
        _cut(*paths)
        assert calls[0]["argv"][0] == str(exe)
