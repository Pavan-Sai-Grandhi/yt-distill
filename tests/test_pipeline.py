from yt_distill import asr, pipeline
from yt_distill.paths import VideoFiles
from yt_distill.timecode import Span


def test_span_cuts_whole_audio_but_not_a_downloaded_slice(data_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(asr, "transcribe", lambda audio, m, lang, cut, offset: calls.append((audio.name, cut, offset)) or [])
    span = Span(750, 1500)
    files = VideoFiles("x", span)
    pipeline.transcript_for({"id": "x"}, files.full_audio, "vaani", "te", span)
    pipeline.transcript_for({"id": "x"}, files.audio, "vaani", "te", span, force=True)
    assert calls == [("audio.opus", (750, 750), 750), ("audio.750-1500.opus", None, 750)]
    assert files.transcript("te", "vaani", "json").exists() and files.transcript("te", "vaani", "md").exists()


def test_transcript_is_cached(data_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(asr, "transcribe", lambda *a, **k: calls.append(1) or [{"start": 0, "end": 1, "text": "x"}])
    for _ in range(2):
        segments, _ = pipeline.transcript_for({"id": "x", "duration": 60}, data_dir / "x" / "audio.opus", "vaani", "te")
    assert len(calls) == 1 and segments == [{"start": 0, "end": 1, "text": "x"}]
