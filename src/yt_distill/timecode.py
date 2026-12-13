"""Video time: [mm:ss] timestamps and spans of a video."""

from dataclasses import dataclass


def fmt_ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def parse_ts(text: str) -> float:
    """'750', '12:30' or '1:02:03' → seconds."""
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3 or not all(p.replace(".", "", 1).isdigit() for p in parts):
        raise ValueError(f"not a timestamp: {text!r} (use 12:30, 1:02:03 or seconds)")
    return sum(float(p) * 60**i for i, p in enumerate(reversed(parts)))


@dataclass(frozen=True)
class Span:
    """A [start, end) slice of one video, in seconds."""

    start: float
    end: float

    @classmethod
    def within(cls, start: float | None, end: float | None, duration: float | None) -> "Span":
        """The requested range clamped to the video; either bound may be open."""
        limit = duration or float("inf")
        span = cls(start or 0, min(end if end is not None else limit, limit))
        if span.length <= 0:
            raise ValueError(f"empty range {span.label}: the start must be before the end and inside the video")
        return span

    @property
    def length(self) -> float:
        return self.end - self.start

    @property
    def tag(self) -> str:
        """Cache-key fragment, e.g. '750-1500'."""
        return f"{int(self.start)}-{int(self.end)}"

    @property
    def label(self) -> str:
        return f"{fmt_ts(self.start)}–{fmt_ts(self.end)}"
