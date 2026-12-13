import pytest

from yt_distill import cli


@pytest.fixture
def jobs(monkeypatch):
    seen = []
    monkeypatch.setattr(cli.pipeline, "run", lambda job: seen.append(job) or 0)
    return seen


def test_bare_url_defaults_to_distill(jobs):
    cli.main(["https://youtu.be/x", "--limit", "2"])
    (job,) = jobs
    assert job.url == "https://youtu.be/x" and job.limit == 2 and job.model is None and job.notes


def test_range_flags_reach_the_pipeline(jobs):
    cli.main(["https://youtu.be/x", "--from", "12:30", "--to", "25:00", "--transcribe-only"])
    (job,) = jobs
    assert (job.start, job.end, job.notes) == (750, 1500, False)


def test_bad_timestamp_is_a_usage_error(jobs):
    with pytest.raises(SystemExit):
        cli.main(["https://youtu.be/x", "--from", "12m"])
    assert not jobs
