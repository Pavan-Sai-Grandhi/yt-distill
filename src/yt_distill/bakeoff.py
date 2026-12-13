"""Compare ASR models on short clips against references you correct by hand.

prepare: cut a clip from each video, transcribe it with every installed model, and seed
         bakeoff/<clip>/reference.txt from the default model's output for you to correct.
score:   character error rate (CER) of each model against the corrected references.
sheet:   one phone-friendly HTML page with each clip's outputs side by side, blind-labelled
         (key in bakeoff/blind_key.json), for a quick "which reads closest" judgement.
"""

import html
import json
import random
import re
import time
import unicodedata
from pathlib import Path

from . import asr, youtube
from .paths import ROOT, write_atomic

BAKEOFF = ROOT / "bakeoff"
SHEET_TEMPLATE = Path(__file__).with_name("bakeoff_sheet.html")
DRAFT = "# status: draft — fix this text to match exactly what is said, then change 'draft' to 'corrected'"


def candidates(language: str) -> list[tuple[str, str, str]]:
    """(label, model, language) for every installed model that can do this language."""
    out = [(m, m, language) for m in asr.ASR_MODELS if (f := asr.model_file(m, language)) and f.exists()]
    if any(m == "turbo" for _, m, _ in out):
        out.append(("turbo-auto", "turbo", "auto"))  # per-chunk language ID; suits code-mixed speech
    return out


def prepare(urls: list[str], start: float | None, length: float, language: str) -> None:
    models = candidates(language)
    for url in urls:
        try:
            vid = youtube.resolve(url).videos[0]["id"]
            meta, audio = youtube.fetch_audio(vid)
        except Exception as e:  # one unavailable video shouldn't sink the rest
            print(f"✗ {url}: {e}")
            continue
        at = start if start is not None else round((meta.get("duration") or 600) * 0.4)
        clip = BAKEOFF / f"{vid}_{int(at)}"
        clip.mkdir(parents=True, exist_ok=True)
        wav = clip / "clip.wav"
        if not wav.exists():  # write-then-rename: an interrupted cut must not look finished
            asr.to_wav(audio, clip / "clip.part.wav", at, length)
            (clip / "clip.part.wav").rename(wav)
        source = {
            "id": vid,
            "title": meta["title"],
            "url": f"{meta['url']}&t={int(at)}",
            "start": at,
            "length": length,
            "language": language,
        }
        (clip / "source.json").write_text(json.dumps(source, ensure_ascii=False, indent=1))
        print(f"{clip.name}: {meta['title']}")
        for label, m, lang in models:
            out = clip / f"{label}.txt"
            if out.exists():
                continue
            t0 = time.monotonic()
            text = "\n".join(s["text"] for s in asr.transcribe(wav, m, lang))
            secs = time.monotonic() - t0
            write_atomic(out, text + "\n")
            timing = clip / "timing.json"
            t = json.loads(timing.read_text()) if timing.exists() else {}
            t[label] = round(length / secs, 1)
            timing.write_text(json.dumps(t))
            print(f"  {label}: {t[label]}x realtime")
        ref = clip / "reference.txt"
        if not ref.exists():
            seed = clip / f"{asr.default_model(language)}.txt"
            ref.write_text(DRAFT + "\n" + (seed.read_text() if seed.exists() else ""))
    print(
        "\nListen to each bakeoff/<clip>/clip.wav (or the source.json URL), correct reference.txt,"
        " then run: yt-distill bakeoff score"
    )


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[^\w\s]", " ", text)  # \w keeps Telugu letters and combining marks
    return " ".join(text.lower().split())


def cer(ref: str, hyp: str) -> float:
    r, h = _norm(ref), _norm(hyp)
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i]
        for j, hc in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / max(len(r), 1)


def score() -> None:
    rows, models = [], set()
    for clip in sorted(p for p in BAKEOFF.glob("*") if (p / "reference.txt").exists()):
        lines = (clip / "reference.txt").read_text().splitlines()
        if not lines or not lines[0].startswith("# status: corrected"):
            print(f"skip {clip.name} (reference still draft)")
            continue
        ref = "\n".join(lines[1:])
        timing = json.loads((clip / "timing.json").read_text()) if (clip / "timing.json").exists() else {}
        res = {m.stem: cer(ref, m.read_text()) for m in clip.glob("*.txt") if m.stem != "reference"}
        models |= res.keys()
        rows.append((clip.name, res, timing))
    if not rows:
        print("No corrected references yet.")
        return
    models = sorted(models)
    lines = ["| clip | " + " | ".join(f"{m} CER" for m in models) + " |", "|---" * (len(models) + 1) + "|"]
    for name, res, _ in rows:
        lines.append(f"| {name} | " + " | ".join(f"{res[m]:.1%}" if m in res else "–" for m in models) + " |")
    mean = {m: sum(r[m] for _, r, _ in rows if m in r) / max(sum(m in r for _, r, _ in rows), 1) for m in models}
    lines.append("| **mean** | " + " | ".join(f"**{mean[m]:.1%}**" for m in models) + " |")
    rtf = {m: [t[m] for *_, t in rows if m in t] for m in models}
    lines.append("| speed (×realtime) | " + " | ".join(f"{sum(v) / len(v):.1f}" if v else "–" for v in rtf.values()) + " |")
    report = "\n".join(lines)
    (BAKEOFF / "report.md").write_text("# ASR bake-off\n\nLower CER is better.\n\n" + report + "\n")
    print(report)


def _output_card(clip: str, label: str, output: Path) -> str:
    """One blind-labelled output: a 'closest' radio and clickable words to mark wrong."""
    words = " ".join(f"<span class=w>{html.escape(w)}</span>" for w in output.read_text().split())
    pick = f'<input type="radio" name="best-{clip}" value="{label}"> <b>Output {label}</b> is closest'
    return (
        f'<div class="out" data-label="{label}"><label class="pick">{pick}</label><span class="count"></span><p>{words}</p></div>'
    )


def sheet(models: list[str] | None = None) -> None:
    clips = sorted(p for p in BAKEOFF.glob("*") if (p / "source.json").exists() and any(p.glob("*.txt")))
    key, cards = {}, []
    for n, clip in enumerate(clips, 1):
        src = json.loads((clip / "source.json").read_text())
        outs = sorted(p for p in clip.glob("*.txt") if p.stem != "reference" and (not models or p.stem in models))
        random.Random(clip.name).shuffle(outs)  # stable per clip, unrelated to model order
        key[clip.name] = {chr(65 + i): p.stem for i, p in enumerate(outs)}
        blocks = "".join(_output_card(clip.name, chr(65 + i), p) for i, p in enumerate(outs))
        cards.append(
            f'<section class="clip" data-clip="{clip.name}"><h2>Clip {n} · {src.get("language", "te")}</h2>'
            f'<p class="t">{html.escape(src["title"])} · <a href="{html.escape(src["url"])}">YouTube</a></p>'
            f'<audio controls preload="none" src="{clip.name}/clip.wav"></audio>'
            f'<div class="grid">{blocks}</div><textarea placeholder="Optional note on this clip"></textarea></section>'
        )
    (BAKEOFF / "blind_key.json").write_text(json.dumps(key, indent=1))
    (BAKEOFF / "sheet.html").write_text(SHEET_TEMPLATE.read_text().replace("{{CARDS}}", "".join(cards)))
    print(f"{BAKEOFF / 'sheet.html'} ({len(clips)} clips)")
