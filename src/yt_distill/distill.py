"""Turn transcripts into notes with headless Claude Code (`claude -p`, uses the subscription)."""

import os
import re
import subprocess
from pathlib import Path

from .paths import GLOSSARY, KB, PROMPTS, write_atomic
from .timecode import Span, fmt_ts
from .youtube import VideoMeta

CLAUDE_MODEL = os.environ.get("YT_DISTILL_CLAUDE_MODEL", "sonnet")
LANGUAGES = {"te": "Telugu", "hi": "Hindi", "ta": "Tamil", "kn": "Kannada", "ml": "Malayalam"}


def _fill(template: str, **values: str) -> str:
    # One pass, so braces inside a transcript are never treated as placeholders.
    return re.sub(r"\{(\w+)\}", lambda m: values.get(m.group(1), m.group(0)), template)


def _prompt(name: str, **values: str) -> str:
    return _fill((PROMPTS / name).read_text(), **values)


def _glossary() -> str:
    return GLOSSARY.read_text() if GLOSSARY.exists() else "(none)"


def _language(code: str) -> str:
    return LANGUAGES.get(code, code)


def claude(prompt: str) -> str:
    out = subprocess.run(
        [
            "claude",
            "-p",
            "--model",
            CLAUDE_MODEL,
            "--tools",
            "",
            "--output-format",
            "text",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--setting-sources",
            "",
        ],
        input=prompt,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0 or not out.stdout.strip():
        # Usage-limit and auth messages arrive on stdout, not stderr.
        raise RuntimeError(f"claude -p failed ({out.returncode}): {(out.stderr or out.stdout).strip()[:500]}")
    return out.stdout.strip()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "untitled"


def part_meta(meta: VideoMeta, span: Span) -> VideoMeta:
    """Metadata for notes on one span of a video: title, link and chapters narrowed to it."""
    chapters = meta.get("chapters") or []
    ends = [c["start"] for c in chapters[1:]] + [float("inf")]
    return meta | VideoMeta(
        title=f"{meta['title']} ({span.label})",
        url=f"{meta['url']}&t={int(span.start)}",
        span=span.tag,
        chapters=[c for c, end in zip(chapters, ends, strict=True) if c["start"] < span.end and end > span.start],
    )


def note_path(meta: VideoMeta) -> Path:
    channel = _slug(meta.get("channel_handle") or meta.get("channel") or "unknown")
    span = f".{meta['span']}" if meta.get("span") else ""
    return KB / "videos" / channel / f"{meta.get('upload_date') or 'undated'}-{meta['id']}{span}.md"


MIXED_BATCH_LINES = 150  # keeps each rewrite well inside the output-token limit


def mixed_script(transcript: str, language: str) -> str:
    """Rewrite English words from native script into Latin (Tinglish/Hinglish), line for line."""
    lines = transcript.splitlines()
    out = []
    for i in range(0, len(lines), MIXED_BATCH_LINES):
        batch = lines[i : i + MIXED_BATCH_LINES]
        prompt = _prompt("mixed-script.md", language=_language(language), glossary=_glossary(), transcript="\n".join(batch))
        rewritten = claude(prompt).splitlines()
        rewritten = [line for line in rewritten if line.strip()]
        # Never lose speech to a rewrite: if lines went missing, keep the original batch.
        out += rewritten if len(rewritten) >= len(batch) * 0.95 else batch
    return "\n".join(out)


def distill_video(meta: VideoMeta, transcript: str, language: str) -> Path:
    chapters = "".join(f"- [{fmt_ts(c['start'])}] {c['title']}\n" for c in meta.get("chapters", []))
    body = claude(
        _prompt(
            "distill-video.md",
            language=_language(language),
            title=meta["title"],
            channel=meta.get("channel") or "",
            url=meta["url"],
            upload_date=meta.get("upload_date") or "unknown",
            chapters=f"Chapters:\n{chapters}" if chapters else "",
            glossary=_glossary(),
            transcript=transcript,
        )
    )
    front = {"video_id": meta["id"], "url": meta["url"], "channel": meta.get("channel"), "upload_date": meta.get("upload_date")}
    if meta.get("span"):
        front["span"] = meta["span"]
    header = "---\n" + "".join(f"{k}: {v}\n" for k, v in front.items()) + f"---\n\n# {meta['title']}\n\n"
    path = note_path(meta)
    write_atomic(path, header + body + "\n")
    return path


def synthesize(kind: str, title: str, notes: list[Path], language: str, channel: str) -> Path:
    joined = "\n\n".join(f"=== Video {i}: {p.read_text()}" for i, p in enumerate(notes, 1))
    body = claude(_prompt("synthesize-playlist.md", kind=kind, title=title, language=_language(language), notes=joined))
    path = KB / "playlists" / _slug(channel) / f"{_slug(title)}.md"
    index = "\n".join(f"{i}. [{_title_of(p)}](../../videos/{p.parent.name}/{p.name})" for i, p in enumerate(notes, 1))
    write_atomic(path, f"# {title}\n\n{body}\n\n## Videos\n\n{index}\n")
    return path


def _title_of(note: Path) -> str:
    m = re.search(r"^# (.+)$", note.read_text(), re.M)
    return m.group(1) if m else note.stem
