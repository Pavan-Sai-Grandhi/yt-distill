from yt_distill.paths import VideoFiles, write_atomic
from yt_distill.timecode import Span


def test_span_files_sit_beside_the_whole_video_files(data_dir):
    whole, part = VideoFiles("x"), VideoFiles("x", Span(750, 1500))
    assert whole.audio == whole.full_audio == part.full_audio == data_dir / "x" / "audio.opus"
    assert part.audio.name == "audio.750-1500.opus" and part.meta == whole.meta
    assert whole.transcript("te", "vaani", "json").name == "transcript.te.vaani.json"
    assert part.transcript("te", "vaani", "mixed.md").name == "transcript.te.vaani.750-1500.mixed.md"


def test_write_atomic_leaves_no_temp_file(tmp_path):
    path = tmp_path / "a" / "b.json"
    write_atomic(path, "{}")
    assert path.read_text() == "{}" and [p.name for p in path.parent.iterdir()] == ["b.json"]
