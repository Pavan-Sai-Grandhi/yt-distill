"""Resolve a YouTube URL to videos and fetch their audio (yt-dlp)."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

import yt_dlp
from yt_dlp.utils import download_range_func

from .paths import VideoFiles, write_atomic
from .timecode import Span

# YouTube needs a JS runtime to solve its player challenge, or audio downloads 403.
# yt-dlp enables only deno by default; also allow node/bun, whichever is installed.
_BASE = {"quiet": True, "no_warnings": True, "noprogress": True, "js_runtimes": {"deno": {}, "node": {}, "bun": {}}}


class Video(TypedDict):
    id: str
    title: str | None
    duration: float | None


class Chapter(TypedDict):
    start: float
    title: str


class VideoMeta(TypedDict, total=False):
    """data/<id>/meta.json. `span` is set only on the copy made for notes on part of a video."""

    id: str
    title: str
    channel: str | None
    channel_handle: str | None
    upload_date: str | None
    duration: float | None
    url: str
    chapters: list[Chapter]
    description: str | None
    span: str


@dataclass
class Source:
    kind: str  # "video" | "playlist" | "channel"
    title: str
    url: str
    videos: list[Video] = field(default_factory=list)  # in source order


def _normalize(url: str) -> str:
    # A bare channel URL lists tabs, not videos; point it at the uploads tab.
    if re.search(r"youtube\.com/(@[^/?#]+|channel/[^/?#]+|c/[^/?#]+)/?$", url):
        return url.rstrip("/") + "/videos"
    return url


def resolve(url: str) -> Source:
    url = _normalize(url)
    with yt_dlp.YoutubeDL(_BASE | {"extract_flat": "in_playlist"}) as ydl:
        info = ydl.extract_info(url, download=False)
    if info.get("_type") != "playlist":
        return Source("video", info["title"], url, [Video(id=info["id"], title=info["title"], duration=info.get("duration"))])
    videos = [
        Video(id=e["id"], title=e.get("title"), duration=e.get("duration"))
        for e in info["entries"]
        if e and e.get("ie_key", "Youtube") == "Youtube" and e.get("id")
    ]
    kind = "playlist" if "list=" in url else "channel"
    return Source(kind, info.get("title") or info["id"], url, videos)


def fetch_audio(video_id: str, span: Span | None = None) -> tuple[VideoMeta, Path]:
    """Download best audio as Opus into data/<id>/ and record metadata; return (meta, audio file).

    With a span only that slice is downloaded, unless the whole audio is already cached (any span can be cut from it).
    """
    files = VideoFiles(video_id, span)
    for cached in dict.fromkeys((files.full_audio, files.audio)):
        if cached.exists() and files.meta.exists():
            return json.loads(files.meta.read_text()), cached
    opts = _BASE | {
        "format": "bestaudio/best",
        "outtmpl": str(files.audio.with_suffix(".%(ext)s")),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "opus"}],
        "sleep_interval_requests": 1,
        "retries": 5,
    }
    if span:
        # Re-encode at the cut: otherwise the slice starts at a segment boundary up to ~10 s early.
        opts |= {"download_ranges": download_range_func(None, [(span.start, span.end)]), "force_keyframes_at_cuts": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
    meta = VideoMeta(
        id=video_id,
        title=info.get("title"),
        channel=info.get("channel"),
        channel_handle=(info.get("uploader_id") or "").lstrip("@") or info.get("channel_id"),
        upload_date=info.get("upload_date"),
        duration=info.get("duration"),
        url=info.get("webpage_url"),
        chapters=[Chapter(start=c["start_time"], title=c["title"]) for c in info.get("chapters") or []],
        description=info.get("description"),
    )
    write_atomic(files.meta, json.dumps(meta, ensure_ascii=False, indent=2))
    return meta, files.audio
