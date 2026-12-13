import fcntl

from yt_distill import asr


def test_pack_merges_short_spans_and_splits_long_ones():
    chunks = asr.pack([(0, 3), (3.5, 6), (6.5, 30)], max_len=12)
    # 0–6 merges; the 23.5 s span splits in two ≤ 12 s pieces, the first of which joins nothing
    assert len(chunks) == 3
    assert all(b - a <= 12 + sum(asr.EDGE_PAD_S) for a, b in chunks)
    assert all(chunks[i][1] <= chunks[i + 1][0] for i in range(len(chunks) - 1)), "padding must not overlap"


def test_pack_pads_edges():
    ((a, b),) = asr.pack([(10, 15)])
    assert a == 10 - asr.EDGE_PAD_S[0] and b == 15 + asr.EDGE_PAD_S[1]


def test_quality_flags_loops():
    segs = [{"start": i, "end": i + 1, "text": "బట్ బట్"} for i in range(20)]
    assert asr.quality(segs, 600)["suspect"]


def test_vaani_runs_on_mlx_only_once_converted(tmp_path, monkeypatch):
    monkeypatch.setattr(asr, "MODELS", tmp_path)
    assert asr.mlx_dir("vaani", "te") is None  # → whisper.cpp fallback
    (tmp_path / "mlx-vaani-te").mkdir()
    (tmp_path / "mlx-vaani-te" / "weights.safetensors").write_bytes(b"x")
    assert asr.mlx_dir("vaani", "te") == tmp_path / "mlx-vaani-te"
    assert asr.mlx_dir("vaani", "hi") is None and asr.mlx_dir("turbo", "te") is None


def test_model_routing_by_language():
    assert asr.default_model("te") == "vaani" and asr.default_model("hi") == "vaani"
    assert asr.default_model("en") == "turbo"
    assert asr.model_file("vaani", "hi").name == "ggml-vaani-large-v3-hi-q8_0.bin"
    assert asr.model_file("turbo", "auto").name == "ggml-large-v3-turbo.bin"
    assert asr.model_file("vaani", "ta") is None
    assert asr.model_file("indic", "te").name == "indic_worker.py" and asr.model_file("indic", "en") is None


def test_gpu_lock_serializes(tmp_path, monkeypatch):
    monkeypatch.setattr(asr, "MODELS", tmp_path)
    with asr.gpu_lock(), open(tmp_path / ".asr.lock") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise AssertionError("lock should be held")
        except BlockingIOError:
            pass


def test_split_writes_each_chunk(tmp_path):
    import wave

    wav = tmp_path / "a.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\0\0" * 16000 * 3)
    files = asr._split(wav, [(0, 1), (1.5, 3)])
    lengths = []
    for f in files:
        with wave.open(str(f)) as w:
            lengths.append(w.getnframes())
    assert lengths == [16000, 24000]
