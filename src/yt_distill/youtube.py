"""Resolve a YouTube URL to videos and fetch their audio (yt-dlp)."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yt_dlp
from yt_dlp.utils import download_range_func

from .asr import fmt_ts
from .paths import video_dir

# YouTube needs a JS runtime to solve its player challenge, or audio downloads 403.
# yt-dlp enables only deno by default; also allow node/bun, whichever is installed.
_BASE = {"quiet": True, "no_warnings": True, "noprogress": True, "js_runtimes": {"deno": {}, "node": {}, "bun": {}}}


@dataclass(frozen=True)
class Span:
    """A [start, end) slice of one video, in seconds."""
    start: float
    end: float

    @property
    def length(self) -> float:
        return self.end - self.start

    @property
    def tag(self) -> str:  # cache-key fragment, e.g. "750-1500"
        return f"{int(self.start)}-{int(self.end)}"

    @property
    def label(self) -> str:
        return f"{fmt_ts(self.start)}–{fmt_ts(self.end)}"


@dataclass
class Source:
    kind: str  # "video" | "playlist" | "channel"
    title: str
    url: str
    videos: list[dict] = field(default_factory=list)  # {id, title, duration} in source order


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
        return Source("video", info["title"], url, [{"id": info["id"], "title": info["title"], "duration": info.get("duration")}])
    videos = [
        {"id": e["id"], "title": e.get("title"), "duration": e.get("duration")}
        for e in info["entries"]
        if e and e.get("ie_key", "Youtube") == "Youtube" and e.get("id")
    ]
    kind = "playlist" if "list=" in url else "channel"
    return Source(kind, info.get("title") or info["id"], url, videos)


def fetch_audio(video_id: str, span: Span | None = None) -> tuple[dict, Path]:
    """Download best audio as Opus into data/<id>/ and record metadata; return (meta, audio file).
    With a span, only that slice is downloaded (audio.<tag>.opus), unless the whole audio is already cached."""
    d = video_dir(video_id)
    meta_path = d / "meta.json"
    audio = d / (f"audio.{span.tag}.opus" if span else "audio.opus")
    for cached in dict.fromkeys((d / "audio.opus", audio)):  # whole audio first: any span can be cut from it
        if cached.exists() and meta_path.exists():
            return json.loads(meta_path.read_text()), cached
    opts = _BASE | {
        "format": "bestaudio/best",
        "outtmpl": str(audio.with_suffix(".%(ext)s")),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "opus"}],
        "sleep_interval_requests": 1,
        "retries": 5,
    }
    if span:
        # Exact cuts: without re-encoding at the cut, the slice starts at a segment boundary up to ~10 s early.
        opts |= {"download_ranges": download_range_func(None, [(span.start, span.end)]), "force_keyframes_at_cuts": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
    meta = {
        "id": video_id,
        "title": info.get("title"),
        "channel": info.get("channel"),
        "channel_handle": (info.get("uploader_id") or "").lstrip("@") or info.get("channel_id"),
        "upload_date": info.get("upload_date"),
        "duration": info.get("duration"),
        "url": info.get("webpage_url"),
        "chapters": [{"start": c["start_time"], "title": c["title"]} for c in info.get("chapters") or []],
        "description": info.get("description"),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return meta, audio
