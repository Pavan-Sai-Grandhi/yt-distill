from yt_distill import distill
from yt_distill.timecode import Span


def test_fill_leaves_braces_in_values_alone():
    assert distill._fill("{a} {b} {c}", a="{b}", b="x") == "{b} x {c}"


def test_mixed_script_keeps_original_batch_if_lines_are_lost(monkeypatch):
    monkeypatch.setattr(distill, "MIXED_BATCH_LINES", 2)
    replies = iter(["[00:01] a in Latin\n[00:02] b in Latin", "[00:03] only one line back"])
    monkeypatch.setattr(distill, "claude", lambda prompt: next(replies))
    text = "[00:01] a\n[00:02] b\n[00:03] c\n[00:04] d"
    assert distill.mixed_script(text, "te").splitlines() == ["[00:01] a in Latin", "[00:02] b in Latin", "[00:03] c", "[00:04] d"]


def test_part_meta_narrows_title_link_and_chapters():
    chapters = [{"start": s, "title": t} for s, t in ((0, "a"), (600, "b"), (1200, "c"), (1800, "d"))]
    meta = {"id": "x", "title": "T", "url": "https://www.youtube.com/watch?v=x", "chapters": chapters}
    part = distill.part_meta(meta, Span(750, 1500))
    assert part["title"] == "T (12:30–25:00)" and part["url"].endswith("&t=750") and part["span"] == "750-1500"
    assert [c["title"] for c in part["chapters"]] == ["b", "c"]
    assert distill.note_path(part | {"upload_date": "20260101"}).name == "20260101-x.750-1500.md"
