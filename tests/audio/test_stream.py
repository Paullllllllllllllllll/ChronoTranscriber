"""Tests for the audio chunk stream: chunk naming, skipping, streaming."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any

import pytest

from chronotranscriber.sources.audio.chunker import ChunkSpec
from chronotranscriber.sources.audio.stream import (
    AudioChunkPayload,
    audio_chunk_name,
    chunk_names,
    is_whole_file_plan,
    parse_audio_chunk_index,
    stream_audio_chunks,
)


def _fake_cut(monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]) -> None:
    """Replace cut_segment with a recorder that writes a dummy chunk file."""

    def _cut(
        src: Path,
        dst: Path,
        *,
        start: float,
        duration: float | None,
        chunk_format: str,
        mono: bool,
        sample_rate: int,
    ) -> None:
        calls.append(
            {
                "src": src,
                "dst": dst,
                "start": start,
                "duration": duration,
                "chunk_format": chunk_format,
                "mono": mono,
                "sample_rate": sample_rate,
            }
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(f"chunk@{start}".encode())

    monkeypatch.setattr("chronotranscriber.sources.audio.stream.cut_segment", _cut)


def _forbid_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any cut_segment call an outright test failure."""

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("cut_segment must not be called for a whole-file plan")

    monkeypatch.setattr("chronotranscriber.sources.audio.stream.cut_segment", _boom)


async def _collect(
    source: Path, specs: list[ChunkSpec], work_dir: Path | None, **changes: Any
) -> list[AudioChunkPayload]:
    """Stream the chunks of *source* as mono MP3 at 16 kHz, with *changes*."""
    options: dict[str, Any] = {
        "chunk_format": "mp3",
        "mono": True,
        "sample_rate": 16000,
    }
    stream = stream_audio_chunks(
        source, specs=specs, work_dir=work_dir, **{**options, **changes}
    )
    return [payload async for payload in stream]


@pytest.mark.unit
class TestAudioChunkName:
    @pytest.mark.parametrize(
        ("source", "index", "suffix", "expected"),
        [
            ("rec.wav", 0, ".mp3", "rec_chunk_0001.mp3"),
            ("rec.wav", 8, ".mp3", "rec_chunk_0009.mp3"),
            ("rec.wav", 0, ".MP3", "rec_chunk_0001.mp3"),
            ("REC.WAV", 0, ".wav", "REC_chunk_0001.wav"),
            ("rec.wav", 9999, ".mp3", "rec_chunk_10000.mp3"),
        ],
        ids=[
            "one-based",
            "zero-padded-to-four-digits",
            "suffix-lowercased",
            "stem-case-preserved",
            "field-widens-beyond-9999",
        ],
    )
    def test_chunk_name(
        self, source: str, index: int, suffix: str, expected: str
    ) -> None:
        assert audio_chunk_name(Path(source), index, suffix) == expected


@pytest.mark.unit
class TestParseAudioChunkIndex:
    @pytest.mark.parametrize("index", [0, 1, 42, 9998, 9999, 12345])
    def test_round_trip(self, index: int) -> None:
        name = audio_chunk_name(Path("recording.m4a"), index, ".mp3")
        assert parse_audio_chunk_index(name) == index

    @pytest.mark.parametrize("name", ["  rec_chunk_0003.mp3 \n", "rec_chunk_0003.MP3"])
    def test_whitespace_and_an_uppercase_suffix_are_tolerated(self, name: str) -> None:
        assert parse_audio_chunk_index(name) == 2

    @pytest.mark.parametrize(
        "name",
        [
            "",
            "page_0001.png",
            "rec_chunk_12.mp3",
            "rec_chunk_0001",
            "rec_chunk_abcd.mp3",
            "rec.mp3",
        ],
    )
    def test_non_chunk_names_return_none(self, name: str) -> None:
        assert parse_audio_chunk_index(name) is None


@pytest.mark.unit
class TestChunkNames:
    def test_a_whole_file_plan_keeps_the_source_suffix(self) -> None:
        specs = [ChunkSpec(index=0, start_seconds=0.0, duration_seconds=None)]
        assert is_whole_file_plan(specs)
        assert chunk_names(Path("rec.WAV"), specs, "mp3") == ["rec_chunk_0001.wav"]

    @pytest.mark.parametrize(
        ("chunk_format", "suffix"), [("mp3", ".mp3"), ("wav16", ".wav")]
    )
    def test_cut_chunks_take_the_chunk_format(
        self, chunk_format: str, suffix: str
    ) -> None:
        specs = [
            ChunkSpec(index=0, start_seconds=0.0, duration_seconds=60.0),
            ChunkSpec(index=1, start_seconds=58.0, duration_seconds=None),
        ]
        assert not is_whole_file_plan(specs)
        assert chunk_names(Path("rec.m4a"), specs, chunk_format) == [
            f"rec_chunk_0001{suffix}",
            f"rec_chunk_0002{suffix}",
        ]

    async def test_a_cut_plan_needs_a_work_directory(
        self, sample_audio_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _forbid_cut(monkeypatch)
        specs = [ChunkSpec(index=0, start_seconds=0.0, duration_seconds=60.0)]
        with pytest.raises(ValueError, match="work_dir"):
            await _collect(sample_audio_file, specs, None)


@pytest.mark.unit
class TestAudioChunkPayload:
    @pytest.fixture
    def payload(self, tmp_path: Path) -> AudioChunkPayload:
        chunk = tmp_path / "rec_chunk_0002.mp3"
        chunk.write_bytes(b"audio-bytes")
        return AudioChunkPayload(
            index=1,
            image_name=chunk.name,
            path=chunk,
            mime_type="audio/mp3",
            source_file=str(tmp_path / "rec.wav"),
            start_seconds=600.0,
            duration_seconds=600.0,
            byte_size=len(b"audio-bytes"),
            sha256=hashlib.sha256(b"audio-bytes").hexdigest(),
        )

    async def test_the_chunk_is_read_raw_and_as_base64(
        self, payload: AudioChunkPayload
    ) -> None:
        assert await payload.read_bytes() == b"audio-bytes"
        expected = base64.b64encode(b"audio-bytes").decode("utf-8")
        assert await payload.read_base64() == expected

    def test_provenance(self, payload: AudioChunkPayload) -> None:
        assert payload.provenance() == {
            "sha256": hashlib.sha256(b"audio-bytes").hexdigest(),
            "byte_size": len(b"audio-bytes"),
            "source_file": payload.source_file,
            "chunk_index": 1,
            "start_seconds": 600.0,
            "duration_seconds": 600.0,
            "is_whole_file": False,
        }


@pytest.mark.unit
async def test_a_whole_file_plan_sends_the_source_untouched(
    sample_audio_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_cut(monkeypatch)
    specs = [ChunkSpec(index=0, start_seconds=0.0, duration_seconds=None)]
    work_dir = tmp_path / "work"

    (payload,) = await _collect(sample_audio_file, specs, work_dir)

    raw = sample_audio_file.read_bytes()
    assert payload.path == sample_audio_file
    assert payload.is_whole_file is True
    assert payload.index == 0
    assert payload.image_name == "sample_recording_chunk_0001.wav"
    assert payload.mime_type == "audio/wav"
    assert payload.source_file == str(sample_audio_file)
    assert payload.byte_size == len(raw)
    assert payload.sha256 == hashlib.sha256(raw).hexdigest()
    assert await _collect(sample_audio_file, specs, work_dir, skip_indices={0}) == []
    assert not work_dir.exists()


@pytest.mark.unit
class TestStreamMultiChunk:
    @pytest.fixture
    def specs(self) -> list[ChunkSpec]:
        return [
            ChunkSpec(index=0, start_seconds=0.0, duration_seconds=600.0),
            ChunkSpec(index=1, start_seconds=600.0, duration_seconds=600.0),
            ChunkSpec(index=2, start_seconds=1200.0, duration_seconds=None),
        ]

    async def test_cuts_and_yields_one_payload_per_spec(
        self,
        sample_audio_file: Path,
        tmp_path: Path,
        specs: list[ChunkSpec],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[dict[str, Any]] = []
        _fake_cut(monkeypatch, calls)
        work_dir = tmp_path / "work" / "audio_chunks"

        payloads = await _collect(sample_audio_file, specs, work_dir)

        assert len(calls) == 3
        assert [p.index for p in payloads] == [0, 1, 2]
        assert [p.path.relative_to(work_dir).as_posix() for p in payloads] == [
            "sample_recording_chunk_0001.mp3",
            "sample_recording_chunk_0002.mp3",
            "sample_recording_chunk_0003.mp3",
        ]
        assert [p.image_name for p in payloads] == [p.path.name for p in payloads]
        first = payloads[0]
        raw = first.path.read_bytes()
        assert first.is_whole_file is False
        assert first.byte_size == len(raw)
        assert first.sha256 == hashlib.sha256(raw).hexdigest()
        assert first.mime_type == "audio/mp3"
        assert [p.start_seconds for p in payloads] == [0.0, 600.0, 1200.0]
        # An open-ended chunk reports no length.
        assert [p.duration_seconds for p in payloads] == [600.0, 600.0, 0.0]

    async def test_cut_arguments_mirror_the_specs(
        self,
        sample_audio_file: Path,
        tmp_path: Path,
        specs: list[ChunkSpec],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[dict[str, Any]] = []
        _fake_cut(monkeypatch, calls)
        encoding = {"chunk_format": "wav16", "mono": False, "sample_rate": 22050}
        await _collect(sample_audio_file, specs, tmp_path / "work", **encoding)
        assert [c["start"] for c in calls] == [0.0, 600.0, 1200.0]
        assert [c["duration"] for c in calls] == [600.0, 600.0, None]
        assert all(call.items() >= encoding.items() for call in calls)

    async def test_skipped_indices_are_neither_cut_nor_yielded(
        self,
        sample_audio_file: Path,
        tmp_path: Path,
        specs: list[ChunkSpec],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[dict[str, Any]] = []
        _fake_cut(monkeypatch, calls)
        payloads = await _collect(
            sample_audio_file, specs, tmp_path / "work", skip_indices={1}
        )
        assert [p.index for p in payloads] == [0, 2]
        assert [c["start"] for c in calls] == [0.0, 1200.0]

    @pytest.mark.parametrize(
        ("source", "chunk_format", "suffix", "mime"),
        [
            ("rec.m4a", "wav16", ".wav", "audio/wav"),
            ("rec.wav", "copy", ".wav", "audio/wav"),
            ("rec.xyz", "copy", ".xyz", "application/octet-stream"),
        ],
    )
    async def test_suffix_and_mime_type_follow_the_chunk_format(
        self,
        tmp_path: Path,
        specs: list[ChunkSpec],
        monkeypatch: pytest.MonkeyPatch,
        source: str,
        chunk_format: str,
        suffix: str,
        mime: str,
    ) -> None:
        path = tmp_path / source
        path.write_bytes(b"raw")
        _fake_cut(monkeypatch, [])
        payloads = await _collect(
            path, specs, tmp_path / "work", chunk_format=chunk_format
        )
        assert payloads[0].image_name == f"rec_chunk_0001{suffix}"
        assert payloads[0].mime_type == mime

    async def test_a_failing_cut_yields_the_other_chunks_then_raises(
        self,
        sample_audio_file: Path,
        tmp_path: Path,
        specs: list[ChunkSpec],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _cut(src: Path, dst: Path, *, start: float, **_kwargs: Any) -> None:
            if start == 600.0:
                raise RuntimeError("ffmpeg failed")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"ok")

        monkeypatch.setattr("chronotranscriber.sources.audio.stream.cut_segment", _cut)
        payloads: list[AudioChunkPayload] = []
        with pytest.raises(RuntimeError, match="1 chunk"):
            async for payload in stream_audio_chunks(
                sample_audio_file,
                specs=specs,
                work_dir=tmp_path / "work",
                chunk_format="mp3",
                mono=True,
                sample_rate=16000,
            ):
                payloads.append(payload)
        assert [p.index for p in payloads] == [0, 2]
