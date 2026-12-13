from yt_distill import youtube


def test_channel_url_points_at_uploads():
    assert youtube._normalize("https://www.youtube.com/@moneypurse") == "https://www.youtube.com/@moneypurse/videos"
    assert youtube._normalize("https://www.youtube.com/watch?v=x") == "https://www.youtube.com/watch?v=x"
