import pytest

from yt_distill.timecode import Span, fmt_ts, parse_ts


def test_fmt_ts():
    assert fmt_ts(75) == "01:15" and fmt_ts(3725) == "1:02:05"


def test_parse_ts():
    assert parse_ts("750") == 750 and parse_ts("12:30") == 750 and parse_ts("1:02:03") == 3723
    for bad in ("", "1:2:3:4", "12m", "-5"):
        with pytest.raises(ValueError):
            parse_ts(bad)


def test_span_names():
    span = Span(750, 1500)
    assert (span.length, span.tag, span.label) == (750, "750-1500", "12:30–25:00")


def test_span_within_clamps_and_opens_bounds():
    assert Span.within(None, 1500, 3600) == Span(0, 1500)
    assert Span.within(750, None, 3600) == Span(750, 3600)
    assert Span.within(750, 9999, 3600) == Span(750, 3600)
    for start, end in ((1500, 750), (4000, None)):
        with pytest.raises(ValueError):
            Span.within(start, end, 3600)
