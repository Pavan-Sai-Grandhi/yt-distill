"""Speech-to-text: VAD → short speech chunks → one of three decoders (MLX, IndicConformer, whisper.cpp).

Telugu costs so many BPE tokens per second that a full 30 s Whisper window overflows the decoder and gets
truncated, and the Vaani fine-tune loops when decoding with timestamps. So speech is packed into short chunks
and each is decoded on its own, without timestamps.
"""

import contextlib
import fcntl
import json
import math
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import TypedDict

from .paths import MODELS
from .timecode import fmt_ts


class Segment(TypedDict):
    start: float  # seconds into the video
    end: float
    text: str


# Model family → ggml file per spoken language ("*" = any language, incl. "auto" per chunk).
ASR_MODELS = {
    # ARTPARK-IISc/whisper-large-v3-vaani-{telugu,hindi}, converted + q8_0 by scripts/setup_models.sh.
    # Decoded on MLX when models/mlx-vaani-<lang>/ exists (see mlx_dir), else with these files on whisper.cpp.
    "vaani": {"te": "ggml-vaani-large-v3-te-q8_0.bin", "hi": "ggml-vaani-large-v3-hi-q8_0.bin"},
    "turbo": {"*": "ggml-large-v3-turbo.bin"},  # stock Whisper
    "indic": {},  # AI4Bharat IndicConformer (not whisper.cpp; see indic_worker.py), languages in INDIC_LANGS
}
INDIC_LANGS = set("as bn brx doi gu hi kn kok ks mai ml mni mr ne or pa sa sat sd ta te ur".split())  # noqa: SIM905


def _uv_env(*packages: str) -> list[str]:
    """A throwaway uv environment for a worker script, so the package itself stays dependency-light."""
    return ["uv", "run", "--no-project", "--python", "3.12", *(x for p in packages for x in ("--with", p)), "python", "-I"]


# onnxruntime/onnx pinned: newer versions reject the Hugging Face cache layout.
INDIC_ENV = _uv_env("transformers", "onnxruntime==1.20.1", "onnx==1.20.1", "torch", "numpy")
MLX_ENV = _uv_env("mlx-whisper")
DEFAULT_MODEL = {"te": "vaani", "hi": "vaani"}  # anything else falls back to turbo
VAD_MODEL = "ggml-silero-v5.1.2.bin"


def default_model(language: str) -> str:
    return DEFAULT_MODEL.get(language, "turbo")


def model_file(name: str, language: str) -> Path | None:
    if name == "indic":
        return Path(__file__).with_name("indic_worker.py") if language in INDIC_LANGS else None
    files = ASR_MODELS[name]
    f = files.get(language) or files.get("*")
    return MODELS / f if f else None


def mlx_dir(name: str, language: str) -> Path | None:
    """The MLX copy of a Vaani model, if setup_models.sh made one: ~5× faster than whisper.cpp (mlx_worker.py)."""
    d = MODELS / f"mlx-{name}-{language}"
    return d if name == "vaani" and (d / "weights.safetensors").exists() else None


def model_path(name: str, language: str) -> Path:
    p = model_file(name, language)
    if p is None:
        options = sorted(INDIC_LANGS) if name == "indic" else ASR_MODELS[name]
        raise SystemExit(f"ASR model '{name}' has no '{language}' variant; options: {', '.join(options)}")
    if not p.exists():
        raise SystemExit(f"ASR model '{name}' ({language}) missing at {p}; run scripts/setup_models.sh")
    return p


def to_wav(src: Path, dst: Path, start: float | None = None, length: float | None = None) -> None:
    """16 kHz mono PCM, optionally a [start, start+length) slice."""
    cut = (["-ss", str(start)] if start is not None else []) + (["-t", str(length)] if length else [])
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *cut, "-i", str(src), "-ar", "16000", "-ac", "1", str(dst)],
        check=True,
    )


CHUNK_MAX_S = 5.0  # longer chunks silently drop speech: Whisper hits its 224-token cap, IndicConformer just stops
EDGE_PAD_S = (0.2, 0.4)  # VAD clips word tails; without this the last word of a chunk is lost
_VAD_LINE = re.compile(r"start = ([\d.]+), end = ([\d.]+)")


@contextlib.contextmanager
def gpu_lock():
    """One transcription at a time machine-wide: concurrent jobs over-subscribe Metal and can hang the Mac."""
    with open(MODELS / ".asr.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("  waiting for another transcription to finish", flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def speech_spans(wav: Path) -> list[tuple[float, float]]:
    out = subprocess.run(
        ["whisper-vad-speech-segments", "-vm", str(MODELS / VAD_MODEL), "-f", str(wav), "-np"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [(float(a) / 100, float(b) / 100) for a, b in _VAD_LINE.findall(out)]  # centiseconds


def pack(spans: list[tuple[float, float]], max_len: float | None = None) -> list[tuple[float, float]]:
    """Merge adjacent speech spans into chunks ≤ max_len; hard-split spans that are longer."""
    max_len = max_len or CHUNK_MAX_S
    pieces = []
    for a, b in spans:
        n = math.ceil((b - a) / max_len)
        pieces += [(a + (b - a) * i / n, a + (b - a) * (i + 1) / n) for i in range(n)]
    chunks: list[tuple[float, float]] = []
    for a, b in pieces:
        if chunks and b - chunks[-1][0] <= max_len:
            chunks[-1] = (chunks[-1][0], b)
        else:
            chunks.append((a, b))
    pre, post = EDGE_PAD_S
    padded = []
    for i, (a, b) in enumerate(chunks):
        lo = (chunks[i - 1][1] + a) / 2 if i else 0.0
        hi = (b + chunks[i + 1][0]) / 2 if i + 1 < len(chunks) else b + post
        padded.append((max(a - pre, lo), min(b + post, hi)))
    return padded


def transcribe(
    audio: Path, model: str, language: str = "te", cut: tuple[float, float] | None = None, offset: float = 0
) -> list[Segment]:
    """One segment per speech chunk. cut=(start, length) transcribes only that slice of the file;
    offset is added to every timestamp (a slice's position in the video)."""
    with gpu_lock(), tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        to_wav(audio, wav, *(cut or ()))
        chunks = pack(speech_spans(wav))
        texts = _decode(_split(wav, chunks), model, language)
        return [
            Segment(start=round(offset + a, 2), end=round(offset + b, 2), text=t)
            for (a, b), t in zip(chunks, texts, strict=True)
            if t
        ]


def _split(wav: Path, chunks: list[tuple[float, float]]) -> list[Path]:
    """Write each chunk of wav to its own file next to it."""
    with wave.open(str(wav)) as w:
        params, frames = w.getparams(), w.readframes(w.getnframes())
    rate, width = params.framerate, params.sampwidth
    files = []
    for i, (a, b) in enumerate(chunks):
        f = wav.with_name(f"c{i:05d}.wav")
        with wave.open(str(f), "wb") as out:
            out.setparams(params)
            out.writeframes(frames[int(a * rate) * width : int(b * rate) * width])
        files.append(f)
    return files


def _decode(files: list[Path], model: str, language: str) -> list[str]:
    """MLX for converted Vaani models (batched, fastest), IndicConformer, else whisper.cpp."""
    if model == "indic":
        return _worker("IndicConformer", [*INDIC_ENV, str(model_path("indic", language))], files, language)
    if d := mlx_dir(model, language):
        return _worker("MLX", [*MLX_ENV, str(Path(__file__).with_name("mlx_worker.py")), str(d)], files, language)
    return _whisper(files, model, language)


def _whisper(files: list[Path], model: str, language: str) -> list[str]:
    """One whisper-cli process, beam 3: a single process already saturates an M4's GPU."""
    if not files:
        return []
    flags = ["-l", language, "-nt", "-mc", "0", "-bs", "3", "-nf", "-otxt", "-np"]
    inputs = [x for f in files for x in ("-f", str(f))]
    # Each chunk's text goes to <chunk>.wav.txt. stdout repeats it with split multi-byte characters, so discard it.
    cmd = ["whisper-cli", "-m", str(model_path(model, language)), *flags, *inputs]
    out = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if out.returncode != 0:
        raise RuntimeError(f"whisper-cli failed: {out.stderr.decode(errors='replace').strip()[-500:]}")
    # whisper.cpp can split a multi-byte character across tokens; drop the broken bytes.
    raw = (f.with_suffix(".wav.txt").read_bytes().decode("utf-8", "ignore") for f in files)
    return [" ".join(t.replace("\ufffd", "").split()) for t in raw]


def _worker(name: str, cmd: list[str], files: list[Path], language: str) -> list[str]:
    """Run a worker script that takes <out.json> <lang> <chunk.wav>... and writes a JSON list of texts."""
    if not files:
        return []
    result = files[0].with_name("texts.json")
    out = subprocess.run([*cmd, str(result), language, *map(str, files)], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"{name} failed: {out.stderr.strip()[-500:]}")
    return [" ".join(t.split()) for t in json.loads(result.read_text())]


SUSPECT_REPEAT_RATIO = 0.1  # share of segments identical to the previous one: decoder loops
SUSPECT_CHARS_PER_MIN = 150  # real speech runs ~1,000+; far less means dropped speech


def quality(segments: list[Segment], duration: float | None) -> dict:
    """Cheap hallucination signals: repeated segments and text density."""
    texts = [s["text"] for s in segments]
    repeats = sum(1 for a, b in zip(texts, texts[1:], strict=False) if a == b)
    minutes = (duration or (segments[-1]["end"] if segments else 0)) / 60 or 1
    q = {
        "segments": len(texts),
        "repeat_ratio": round(repeats / max(len(texts), 1), 3),
        "chars_per_min": round(sum(map(len, texts)) / minutes),
    }
    q["suspect"] = q["repeat_ratio"] > SUSPECT_REPEAT_RATIO or q["chars_per_min"] < SUSPECT_CHARS_PER_MIN
    return q


def as_text(segments: list[Segment]) -> str:
    return "\n".join(f"[{fmt_ts(s['start'])}] {s['text']}" for s in segments)
