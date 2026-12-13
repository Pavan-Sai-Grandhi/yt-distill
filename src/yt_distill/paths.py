"""Project locations and the on-disk layout of cached work. YT_DISTILL_HOME overrides the root (default: the repo)."""

import os
from dataclasses import dataclass
from pathlib import Path

from .timecode import Span

ROOT = Path(os.environ.get("YT_DISTILL_HOME", Path(__file__).resolve().parents[2]))
MODELS = ROOT / "models"
DATA = ROOT / "data"
KB = ROOT / "kb"  # kb/videos/<channel>/..., kb/playlists/<channel>/...
PROMPTS = ROOT / "prompts"
GLOSSARY = ROOT / "glossary.md"


def write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file, so an interrupted run never leaves a half-written cache entry that looks done."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text)
    tmp.replace(path)


@dataclass(frozen=True)
class VideoFiles:
    """data/<id>/: meta.json, audio.opus and transcripts; a span adds .<start>-<end> to its own files."""

    video_id: str
    span: Span | None = None

    @property
    def dir(self) -> Path:
        d = DATA / self.video_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def _suffix(self) -> str:
        return f".{self.span.tag}" if self.span else ""

    @property
    def meta(self) -> Path:
        return self.dir / "meta.json"

    @property
    def full_audio(self) -> Path:
        return self.dir / "audio.opus"

    @property
    def audio(self) -> Path:
        """This span's own audio file; the full audio when there is no span."""
        return self.dir / f"audio{self._suffix}.opus"

    def transcript(self, language: str, model: str, ext: str) -> Path:
        """ext: 'json' (segments + quality), 'md' (native script) or 'mixed.md' (English in Latin script)."""
        return self.dir / f"transcript.{language}.{model}{self._suffix}.{ext}"
