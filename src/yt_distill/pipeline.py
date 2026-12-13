"""URL → audio → transcript → notes (→ playlist course notes). Every stage is cached per video (and per span)."""

import json
import time
from pathlib import Path

from . import asr, distill, youtube
from .paths import video_dir
from .youtube import Span


def _stem(video_id: str, model: str, language: str, span: Span | None) -> Path:
    """data/<id>/transcript.<lang>.<model>[.<span>] — add .json / .md / .mixed.md."""
    return video_dir(video_id) / (f"transcript.{language}.{model}" + (f".{span.tag}" if span else ""))


def transcript_for(meta: dict, audio: Path, model: str, language: str,
                   span: Span | None = None, force: bool = False) -> tuple[list[dict], dict]:
    stem = _stem(meta["id"], model, language, span)
    cache = Path(f"{stem}.json")
    if cache.exists() and not force:
        data = json.loads(cache.read_text())
        return data["segments"], data["quality"]
    # A span is cut here only from the whole audio; a span-only download is already the slice.
    cut = (span.start, span.length) if span and audio.name == "audio.opus" else None
    duration = span.length if span else meta.get("duration")
    t0 = time.monotonic()
    segments = asr.transcribe(audio, model, language, cut, offset=span.start if span else 0)
    quality = asr.quality(segments, duration) | {"rtf": round((duration or 0) / max(time.monotonic() - t0, 1e-6), 1)}
    cache.write_text(json.dumps({"model": model, "quality": quality, "segments": segments}, ensure_ascii=False, indent=1))
    Path(f"{stem}.md").write_text(asr.as_text(segments) + "\n")
    return segments, quality


def mixed_for(stem: Path, language: str, segments: list[dict], force: bool) -> str:
    """Code-mixed (Tinglish/Hinglish) transcript; cached next to the native-script one."""
    path = Path(f"{stem}.mixed.md")
    if path.exists() and not force:
        return path.read_text()
    text = distill.mixed_script(asr.as_text(segments), language)
    path.write_text(text + "\n")
    return text


def part_meta(meta: dict, span: Span) -> dict:
    """Metadata for notes on one span: title, link and chapters narrowed to it."""
    chapters = meta.get("chapters") or []
    ends = [c["start"] for c in chapters[1:]] + [float("inf")]
    return meta | {
        "title": f"{meta['title']} ({span.label})",
        "url": f"{meta['url']}&t={int(span.start)}",
        "span": span.tag,
        "chapters": [c for c, end in zip(chapters, ends) if c["start"] < span.end and end > span.start],
    }


def run(url: str, model: str | None, language: str, limit: int | None, notes: bool, force: bool,
        dry_run: bool = False, start: float | None = None, end: float | None = None) -> int:
    model = model or asr.default_model(language)
    asr.model_path(model, language)  # fail fast, before any downloads
    src = youtube.resolve(url)
    videos = src.videos[:limit] if limit else src.videos
    span = None
    if start is not None or end is not None:
        if src.kind != "video":
            raise SystemExit("--from/--to need a single video URL, not a playlist or channel")
        duration = videos[0].get("duration") or float("inf")
        span = Span(start or 0, min(end if end is not None else duration, duration))
        if span.length <= 0:
            raise SystemExit(f"empty range {span.label}: --from must be before --to and inside the video")
    if span:
        print(f"{src.kind}: {src.title} — {span.label}, {span.length / 60:.1f} min of audio")
    else:
        hours = sum(v.get("duration") or 0 for v in videos) / 3600
        print(f"{src.kind}: {src.title} — {len(videos)} video(s), {hours:.1f}h of audio")
    if dry_run:
        for v in videos:
            print(f"  {v['id']}  {(v.get('duration') or 0) / 60:5.1f} min  {v.get('title')}")
        return 0

    done: list[Path] = []
    failed: list[tuple[str, str]] = []
    channel = ""
    for i, v in enumerate(videos, 1):
        tag = f"[{i}/{len(videos)}] {v['id']} {v.get('title') or ''}"[:100]
        try:
            print(f"{tag}\n  fetch", flush=True)
            meta, audio = youtube.fetch_audio(v["id"], span)
            channel = channel or meta.get("channel_handle") or meta.get("channel") or ""
            print("  transcribe", flush=True)
            segments, q = transcript_for(meta, audio, model, language, span, force)
            print(f"  {q['segments']} segments, {q['chars_per_min']} chars/min, {q['rtf']}x realtime"
                  + ("  ⚠ suspect transcript" if q["suspect"] else ""), flush=True)
            if not notes:
                continue
            transcript = asr.as_text(segments)
            if language not in ("en", "auto"):
                print("  english → latin script", flush=True)
                transcript = mixed_for(_stem(v["id"], model, language, span), language, segments, force)
            meta = part_meta(meta, span) if span else meta
            note = distill.note_path(meta)
            if note.exists() and not force:
                print(f"  note exists: {note}")
            else:
                print("  distill", flush=True)
                note = distill.distill_video(meta, transcript, language)
                print(f"  → {note}")
            done.append(note)
        except Exception as e:  # keep going; one bad video shouldn't sink a playlist
            failed.append((v["id"], str(e)))
            print(f"  ✗ {e}", flush=True)

    if notes and src.kind != "video" and len(done) > 1:
        print("synthesize", flush=True)
        print(f"  → {distill.synthesize(src.kind, src.title, done, language, channel)}")
    for vid, err in failed:
        print(f"FAILED {vid}: {err}")
    return 1 if failed else 0
