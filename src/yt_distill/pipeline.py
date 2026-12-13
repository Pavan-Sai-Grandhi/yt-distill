"""URL → audio → transcript → notes (→ playlist course notes). Every stage is cached per video and span."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from . import asr, distill, youtube
from .asr import Segment
from .paths import VideoFiles, write_atomic
from .timecode import Span
from .youtube import Source, Video, VideoMeta


@dataclass(frozen=True)
class Job:
    url: str
    language: str = "te"
    model: str | None = None  # None: the default for the language
    limit: int | None = None  # only the first N videos
    notes: bool = True  # False: transcripts only
    force: bool = False  # redo cached transcripts and notes
    dry_run: bool = False
    start: float | None = None  # single video only: transcribe just [start, end)
    end: float | None = None


def transcript_for(
    meta: VideoMeta, audio: Path, model: str, language: str, span: Span | None = None, force: bool = False
) -> tuple[list[Segment], dict]:
    files = VideoFiles(meta["id"], span)
    cache = files.transcript(language, model, "json")
    if cache.exists() and not force:
        data = json.loads(cache.read_text())
        return data["segments"], data["quality"]
    # A span is cut here only from the whole audio; a span-only download is already the slice.
    cut = (span.start, span.length) if span and audio == files.full_audio else None
    duration = span.length if span else meta.get("duration")
    t0 = time.monotonic()
    segments = asr.transcribe(audio, model, language, cut, offset=span.start if span else 0)
    quality = asr.quality(segments, duration) | {"rtf": round((duration or 0) / max(time.monotonic() - t0, 1e-6), 1)}
    write_atomic(cache, json.dumps({"model": model, "quality": quality, "segments": segments}, ensure_ascii=False, indent=1))
    write_atomic(files.transcript(language, model, "md"), asr.as_text(segments) + "\n")
    return segments, quality


def mixed_for(files: VideoFiles, model: str, language: str, segments: list[Segment], force: bool) -> str:
    """Code-mixed (Tinglish/Hinglish) transcript; cached next to the native-script one."""
    path = files.transcript(language, model, "mixed.md")
    if path.exists() and not force:
        return path.read_text()
    text = distill.mixed_script(asr.as_text(segments), language)
    write_atomic(path, text + "\n")
    return text


def _span(job: Job, src: Source) -> Span | None:
    if job.start is None and job.end is None:
        return None
    if src.kind != "video":
        raise SystemExit("--from/--to need a single video URL, not a playlist or channel")
    try:
        return Span.within(job.start, job.end, src.videos[0].get("duration"))
    except ValueError as e:
        raise SystemExit(str(e)) from None


def _process(video: Video, job: Job, model: str, span: Span | None) -> tuple[VideoMeta, Path | None]:
    """Fetch, transcribe and (unless transcripts only) write notes for one video; returns (meta, note path)."""
    print("  fetch", flush=True)
    meta, audio = youtube.fetch_audio(video["id"], span)
    print("  transcribe", flush=True)
    segments, q = transcript_for(meta, audio, model, job.language, span, job.force)
    print(
        f"  {q['segments']} segments, {q['chars_per_min']} chars/min, {q['rtf']}x realtime"
        + ("  ⚠ suspect transcript" if q["suspect"] else ""),
        flush=True,
    )
    if not job.notes:
        return meta, None
    transcript = asr.as_text(segments)
    if job.language not in ("en", "auto"):
        print("  english → latin script", flush=True)
        transcript = mixed_for(VideoFiles(video["id"], span), model, job.language, segments, job.force)
    note_meta = distill.part_meta(meta, span) if span else meta
    note = distill.note_path(note_meta)
    if note.exists() and not job.force:
        print(f"  note exists: {note}")
    else:
        print("  distill", flush=True)
        note = distill.distill_video(note_meta, transcript, job.language)
        print(f"  → {note}")
    return meta, note


def run(job: Job) -> int:
    model = job.model or asr.default_model(job.language)
    asr.model_path(model, job.language)  # fail fast, before any downloads
    src = youtube.resolve(job.url)
    videos = src.videos[: job.limit] if job.limit else src.videos
    span = _span(job, src)
    if span:
        print(f"{src.kind}: {src.title} — {span.label}, {span.length / 60:.1f} min of audio")
    else:
        hours = sum(v.get("duration") or 0 for v in videos) / 3600
        print(f"{src.kind}: {src.title} — {len(videos)} video(s), {hours:.1f}h of audio")
    if job.dry_run:
        for v in videos:
            print(f"  {v['id']}  {(v.get('duration') or 0) / 60:5.1f} min  {v.get('title')}")
        return 0

    notes: list[Path] = []
    failed: list[tuple[str, str]] = []
    channel = ""
    for i, v in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] {v['id']} {v.get('title') or ''}"[:100], flush=True)
        try:
            meta, note = _process(v, job, model, span)
        except Exception as e:  # keep going; one bad video shouldn't sink a playlist
            failed.append((v["id"], str(e)))
            print(f"  ✗ {e}", flush=True)
            continue
        channel = channel or meta.get("channel_handle") or meta.get("channel") or ""
        if note:
            notes.append(note)

    if job.notes and src.kind != "video" and len(notes) > 1:
        print("synthesize", flush=True)
        print(f"  → {distill.synthesize(src.kind, src.title, notes, job.language, channel)}")
    for vid, err in failed:
        print(f"FAILED {vid}: {err}")
    return 1 if failed else 0
