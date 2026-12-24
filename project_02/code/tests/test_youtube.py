from select_posts import select_all_english
from transform import clean_youtube


def fake_detect(text):
    return "en"


def test_youtube_comment_transformation():
    row = {
        "video_id": "video123",
        "comment_id": "comment456",
        "fetched_at": "2026-10-29T12:00:00Z",
        "raw": {
            "snippet": {
                "topLevelComment": {
                    "snippet": {
                        "textOriginal": "I like ChatGPT",
                        "publishedAt": "2026-10-29T11:00:00Z",
                        "authorDisplayName": "Test User",
                    }
                }
            }
        },
    }

    result = clean_youtube(
        row,
        fake_detect,
        {"video123": "ChatGPT product announcement"},
    )

    assert result["post_id"] == "comment456"
    assert result["source"] == "youtube"
    assert result["text"] == "I like ChatGPT"
    assert result["context"] == "ChatGPT product announcement"
    assert result["lang"] == "en"
    assert result["thread"] == "video123"


def test_youtube_english_selection():
    rows = [
        {
            "post_id": "1",
            "source": "youtube",
            "lang": "en",
            "text": "Hello",
            "context": "Video title",
        },
        {
            "post_id": "2",
            "source": "youtube",
            "lang": "es",
            "text": "Hola",
            "context": "Video title",
        },
    ]

    selected = select_all_english(rows)

    assert len(selected) == 1
    assert selected[0]["post_id"] == "1"
    assert selected[0]["context"] == "Video title"