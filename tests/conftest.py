import pytest

from yt_distill import paths


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Point the data/ cache at a temporary folder."""
    monkeypatch.setattr(paths, "DATA", tmp_path)
    return tmp_path
