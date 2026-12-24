from conftest import fake_detect, read_jsonl, write_jsonl

from transform import (
    chan_text,
    clean_4chan_thread,
    clean_bluesky,
    clean_youtube,
    pending_days,
    transform_day,
    video_titles,
)


def raw_post(uri="at://u/1", text="I love Claude", embed=None, reply_root=None, **extra):
    record = {"text": text, "createdAt": "2026-10-20T10:00:00.000Z", "langs": ["en"]}
    if reply_root:
        record["reply"] = {"root": {"uri": reply_root}, "parent": {"uri": reply_root}}
    raw = {"uri": uri, "author": {"did": "did:plc:abc", "handle": "a.bsky.social"},
           "record": record}
    if embed:
        raw["embed"] = embed
    row = {"source": "bluesky", "keyword": "Claude", "uri": uri,
           "fetched_at": "2026-10-20T10:05:00+00:00", "raw": raw}
    row.update(extra)
    return row


LINK = {"$type": "app.bsky.embed.external#view",
        "external": {"uri": "https://x.com", "title": "OpenAI raises prices"}}
QUOTE_WITH_LINK = {"$type": "app.bsky.embed.recordWithMedia#view",
                   "media": {"$type": "app.bsky.embed.external#view",
                             "external": {"title": "Anthropic news"}},
                   "record": {}}


def test_clean_bluesky_common_fields():
    row = clean_bluesky(raw_post(mode="live"), fake_detect)
    assert row == {
        "post_id": "at://u/1", "source": "bluesky",
        "created_at": "2026-10-20T10:00:00.000Z", "collected_at": "2026-10-20T10:05:00+00:00",
        "author": "did:plc:abc", "thread": "at://u/1", "is_reply": False,
        "text": "I love Claude", "context": "", "matched_terms": ["Claude"],
        "lang": "en", "mode": "live",
    }


def test_old_records_without_mode_or_flags_still_work():
    row = clean_bluesky(raw_post(), fake_detect)  # no mode / matched_terms / relevant
    assert row["mode"] == "live"
    assert row["matched_terms"] == ["Claude"]  # recomputed from text, not trusted


def test_link_card_title_is_context():
    assert clean_bluesky(raw_post(embed=LINK), fake_detect)["context"] == "OpenAI raises prices"
    assert clean_bluesky(raw_post(embed=QUOTE_WITH_LINK), fake_detect)["context"] == \
        "Anthropic news"


def test_reply_thread_is_root_post():
    row = clean_bluesky(raw_post(reply_root="at://u/root"), fake_detect)
    assert row["thread"] == "at://u/root"
    assert row["is_reply"] is True


def test_language_falls_back_to_context_when_text_is_empty():
    assert clean_bluesky(raw_post(text="", embed=LINK), fake_detect)["lang"] == "en"
    assert clean_bluesky(raw_post(text="FR: bonjour"), fake_detect)["lang"] == "fr"
    assert clean_bluesky(raw_post(text=""), fake_detect)["lang"] is None


def test_transform_day_merges_live_and_backfill_and_dedupes(tmp_path):
    raw_dir, out_dir = tmp_path / "raw", tmp_path / "clean"
    write_jsonl(raw_dir / "posts_2026-10-06.jsonl",
                [raw_post("at://u/1"), raw_post("at://u/1"), "{not json\n"])
    write_jsonl(raw_dir / "backfill_2026-10-06.jsonl", [raw_post("at://u/2", mode="backfill")])

    stats = transform_day("bluesky", "2026-10-06", raw_dir, out_dir, fake_detect)

    rows = read_jsonl(out_dir / "bluesky" / "2026-10-06.jsonl")
    assert [r["post_id"] for r in rows] == ["at://u/1", "at://u/2"]
    assert stats == {"read": 4, "written": 2, "duplicates": 1, "bad_lines": 1}
    assert not list((out_dir / "bluesky").glob("*.tmp"))


def test_pending_days_skips_today_and_finished_days(tmp_path):
    raw_dir, out_dir = tmp_path / "raw", tmp_path / "clean"
    for day in ("2026-10-26", "2026-10-27", "2026-10-28"):
        write_jsonl(raw_dir / f"posts_{day}.jsonl", [raw_post()])
    write_jsonl(raw_dir / "backfill_2026-10-06.jsonl", [raw_post()])
    write_jsonl(out_dir / "bluesky" / "2026-10-26.jsonl", [{}])

    assert pending_days("bluesky", raw_dir, out_dir, today="2026-10-28") == \
        ["2026-10-06", "2026-10-27"]


# --- 4chan: one raw line is a whole archived thread ---

def chan_thread(thread_id=100, posts=None):
    posts = posts or [
        {"no": 100, "resto": 0, "time": 1792490400, "name": "Anonymous",
         "sub": "Claude thread", "com": "Is Claude &gt; ChatGPT?"},
        {"no": 101, "resto": 100, "time": 1792490460, "name": "Anonymous", "trip": "!abc",
         "com": '<a href="#p100" class="quotelink">&gt;&gt;100</a><br>yes<br>'
                '<span class="quote">&gt;implying</span>'},
        {"no": 102, "resto": 100, "time": 1792490520, "name": "Anonymous"},  # image only
    ]
    return {"source": "4chan", "board": "g", "thread_id": thread_id,
            "fetched_at": "2026-10-20T00:00:03+00:00", "raw": {"posts": posts}}


def test_chan_text_strips_html_and_reply_links():
    assert chan_text('<a href="#p1" class="quotelink">&gt;&gt;1</a><br>don&#039;t<wbr>go') == \
        "don'tgo"
    assert chan_text('a<br><span class="quote">&gt;greentext</span>') == "a\n>greentext"
    assert chan_text(None) == ""


def test_clean_4chan_thread_gives_one_row_per_post():
    rows = clean_4chan_thread(chan_thread(), fake_detect)
    assert [r["post_id"] for r in rows] == ["g/100", "g/101", "g/102"]
    assert rows[0] == {
        "post_id": "g/100", "source": "4chan",
        "created_at": "2026-10-20T10:00:00+00:00", "collected_at": "2026-10-20T00:00:03+00:00",
        "author": None, "thread": "g/100", "is_reply": False,
        "text": "Is Claude > ChatGPT?", "context": "",
        "matched_terms": ["ChatGPT", "Claude"], "lang": "en", "mode": "live",
    }
    assert rows[1]["author"] == "!abc"  # tripcode is the only stable identity
    assert rows[1]["is_reply"] is True and rows[1]["thread"] == "g/100"
    assert rows[1]["text"] == "yes\n>implying"
    assert rows[2]["text"] == "" and rows[2]["lang"] is None


def test_transform_day_4chan_explodes_threads(tmp_path):
    raw_dir, out_dir = tmp_path / "raw", tmp_path / "clean"
    write_jsonl(raw_dir / "threads_2026-10-20.jsonl", [chan_thread(), "{bad\n"])
    stats = transform_day("4chan", "2026-10-20", raw_dir, out_dir, fake_detect)
    assert stats == {"read": 2, "written": 3, "duplicates": 0, "bad_lines": 1}
    assert len(read_jsonl(out_dir / "4chan" / "2026-10-20.jsonl")) == 3


# --- YouTube: comments, with the video title (from videos_*.jsonl) as context ---

def yt_comment(cid="c1", video="v1", text="Claude rocks"):
    snippet = {"videoId": video, "textDisplay": text.replace("&", "&amp;"),
               "textOriginal": text, "authorChannelId": {"value": "UCauthor"},
               "publishedAt": "2026-10-20T09:00:00Z"}
    return {"source": "youtube", "record_type": "top_level_comment", "video_id": video,
            "comment_id": cid, "fetched_at": "2026-10-20T10:00:00+00:00",
            "raw": {"id": cid, "snippet": {"videoId": video,
                                           "topLevelComment": {"id": cid, "snippet": snippet}}}}


def yt_video(video="v1", title="OpenAI vs Anthropic"):
    return {"source": "youtube", "record_type": "video", "video_id": video,
            "fetched_at": "2026-10-19T04:00:00+00:00",
            "raw": {"id": video, "snippet": {"title": title}}}


def test_clean_youtube_uses_plain_text_and_video_title():
    row = clean_youtube(yt_comment(text="Q&A: Claude rocks"), fake_detect,
                        {"v1": "OpenAI vs Anthropic"})
    assert row == {
        "post_id": "c1", "source": "youtube",
        "created_at": "2026-10-20T09:00:00Z", "collected_at": "2026-10-20T10:00:00+00:00",
        "author": "UCauthor", "thread": "v1", "is_reply": False,
        "text": "Q&A: Claude rocks", "context": "OpenAI vs Anthropic",
        "matched_terms": ["Claude"], "lang": "en", "mode": "live",
    }
    assert clean_youtube(yt_comment(video="v9"), fake_detect, {})["context"] == ""


def test_video_titles_reads_only_days_up_to_the_given_day(tmp_path):
    write_jsonl(tmp_path / "videos_2026-10-19.jsonl", [yt_video("v1", "old")])
    write_jsonl(tmp_path / "videos_2026-10-20.jsonl", [yt_video("v2", "same day")])
    write_jsonl(tmp_path / "videos_2026-10-21.jsonl", [yt_video("v3", "future")])
    assert video_titles(tmp_path, "2026-10-20") == {"v1": "old", "v2": "same day"}


def test_transform_day_youtube_joins_title_from_earlier_day(tmp_path):
    raw_dir, out_dir = tmp_path / "raw", tmp_path / "clean"
    write_jsonl(raw_dir / "videos_2026-10-19.jsonl", [yt_video()])
    write_jsonl(raw_dir / "comments_2026-10-20.jsonl", [yt_comment("c1"), yt_comment("c1")])
    stats = transform_day("youtube", "2026-10-20", raw_dir, out_dir, fake_detect)
    rows = read_jsonl(out_dir / "youtube" / "2026-10-20.jsonl")
    assert stats == {"read": 2, "written": 1, "duplicates": 1, "bad_lines": 0}
    assert rows[0]["context"] == "OpenAI vs Anthropic"
