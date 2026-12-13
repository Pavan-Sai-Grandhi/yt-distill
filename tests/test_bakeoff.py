from yt_distill import asr, bakeoff


def test_cer_ignores_punctuation_and_spacing():
    assert bakeoff.cer("నార్మల్ క్యాండిల్, ఓకే!", "నార్మల్  క్యాండిల్ ఓకే") == 0
    assert 0 < bakeoff.cer("abcd", "abce") == 0.25


def test_score_skips_draft_references(tmp_path, monkeypatch):
    clip = tmp_path / "c1"
    clip.mkdir()
    (clip / "reference.txt").write_text(bakeoff.DRAFT + "\nనమస్కారం\n")
    (clip / "vaani.txt").write_text("నమస్కారం\n")
    monkeypatch.setattr(bakeoff, "BAKEOFF", tmp_path)
    bakeoff.score()
    assert not (tmp_path / "report.md").exists()
    (clip / "reference.txt").write_text("# status: corrected\nనమస్కారం\n")
    bakeoff.score()
    assert "0.0%" in (tmp_path / "report.md").read_text()


def test_bakeoff_adds_auto_variant_when_turbo_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(asr, "MODELS", tmp_path)
    (tmp_path / "ggml-large-v3-turbo.bin").touch()
    assert bakeoff.candidates("hi") == [("turbo", "turbo", "hi"), ("indic", "indic", "hi"), ("turbo-auto", "turbo", "auto")]
    assert ("indic", "indic", "en") not in bakeoff.candidates("en")


def test_sheet_renders_from_template(tmp_path, monkeypatch):
    import json

    clip = tmp_path / "c1"
    clip.mkdir()
    (clip / "source.json").write_text(json.dumps({"title": "T", "url": "https://youtu.be/x", "language": "te"}))
    (clip / "vaani.txt").write_text("నమస్కారం\n")
    monkeypatch.setattr(bakeoff, "BAKEOFF", tmp_path)
    bakeoff.sheet()
    page = (tmp_path / "sheet.html").read_text()
    assert "{{CARDS}}" not in page and 'data-clip="c1"' in page
