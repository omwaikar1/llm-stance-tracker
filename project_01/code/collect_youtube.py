"""Collect YouTube videos and top-level comments for team 06.

Normal runs discover recent uploads and revisit recent videos.
Use --search for the proposal's occasional OpenAI/Anthropic keyword search.
Records use the shared helpers in common.py.
"""

import argparse
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from common import SeenSet, append_jsonl, get_logger, source_dir, utc_now_iso


SOURCE = "youtube"
API = "https://www.googleapis.com/youtube/v3"
HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

log = get_logger(SOURCE)

# Add VERIFIED uploads playlist IDs here. Start with just one channel.
# The names are labels for your records.
UPLOADS_PLAYLISTS = {
    # "OpenAI": "UU...",
    # "Anthropic": "UU...",
    # "AI news channel": "UU...",


"Anthropic": "UUrDwWp7EBBv4NwvScIpBDOA",
"OpenAI": "UUXZCJLdBC09xxGZ6gcdrc6A",
"The Verge": "UUddiUEpeqJcYeBxX1IVBKvQ",
"Bloomberg Tech": "UUrM7B7SL_g1edFOnmj-SDKg"
}

SEARCH_TERMS = ("OpenAI", "Anthropic")
RELEVANCE_TERMS = ("openai", "chatgpt", "anthropic", "claude")


class APIError(Exception):
    """A YouTube API error without printing the API key in its URL."""


def get_json(session, endpoint, **params):
    """Call one YouTube Data API endpoint, with a short retry for server errors."""
    for attempt in range(3):
        try:
            response = session.get(
                f"{API}/{endpoint}",
                params={"key": os.environ["YOUTUBE_API_KEY"], **params},
                timeout=30,
            )
        except requests.RequestException as exc:
            if attempt == 2:
                raise APIError(
                    f"{endpoint}: network error ({type(exc).__name__})"
                ) from None
            time.sleep(2 ** attempt)
            continue

        if response.status_code in (429, 500, 502, 503, 504):
            if attempt < 2:
                time.sleep(2 ** attempt)
                continue

        if not response.ok:
            # Do not include response.url: it contains the API key.
            try:
                reason = (
                    response.json()
                    .get("error", {})
                    .get("errors", [{}])[0]
                    .get("reason", "unknown")
                )
            except ValueError:
                reason = "unknown"
            raise APIError(
                f"{endpoint}: HTTP {response.status_code}, reason={reason}"
            )

        return response.json()

    raise APIError(f"{endpoint}: request failed after retries")


def discover_uploads(session):
    """Get the 50 most recent uploads from each configured channel."""
    found = {}

    for channel_name, playlist_id in UPLOADS_PLAYLISTS.items():
        result = get_json(
            session,
            "playlistItems",
            part="snippet,contentDetails",
            playlistId=playlist_id,
            maxResults=50,
        )

        count = 0
        for item in result.get("items", []):
            video_id = item.get("contentDetails", {}).get("videoId")
            if video_id:
                found[video_id] = {
                    "discovery": "uploads_playlist",
                    "discovery_label": channel_name,
                }
                count += 1

        log.info("%s: discovered %d playlist videos", channel_name, count)

    return found


def discover_search(session):
    """Occasional keyword search; run with --search only twice daily."""
    found = {}

    for term in SEARCH_TERMS:
        result = get_json(
            session,
            "search",
            part="snippet",
            q=term,
            type="video",
            order="date",
            maxResults=50,
        )

        count = 0
        for item in result.get("items", []):
            video_id = item.get("id", {}).get("videoId")
            if video_id:
                found[video_id] = {
                    "discovery": "keyword_search",
                    "discovery_label": term,
                }
                count += 1

        log.info("%s: discovered %d search videos", term, count)

    return found


def relevant_video(video, discovery):
    """Filter general news uploads; retain official-channel and search finds."""
    # if discovery["discovery"] == "keyword_search":
    #     return True

    channel = discovery["discovery_label"].lower()
    if channel in ("openai", "anthropic"):
        return True

    snippet = video.get("snippet", {})
    text = (
        snippet.get("title", "") + " " + snippet.get("description", "")
    ).lower()
    return any(term in text for term in RELEVANCE_TERMS)


def load_tracked():
    """Read persistent video IDs to revisit on later runs."""
    path = source_dir(SOURCE) / "tracked_videos.json"
    if not path.exists():
        return {}

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def save_tracked(tracked):
    """Replace the small tracking file after saving all newly found videos."""
    path = source_dir(SOURCE) / "tracked_videos.json"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(tracked, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def save_new_videos(session, discoveries, seen, rejected, tracked):
    """Fetch video details in batches, then save relevant new videos."""
    new_ids = [
        video_id
        for video_id, discovery in discoveries.items()
        if video_id not in seen
        and (
            discovery["discovery"] == "keyword_search"
            or video_id not in rejected
        )
    ]
    saved = 0

    for start in range(0, len(new_ids), 50):
        batch = new_ids[start:start + 50]
        result = get_json(
            session,
            "videos",
            part="snippet,statistics",
            id=",".join(batch),
        )

        for video in result.get("items", []):
            video_id = video["id"]
            discovery = discoveries[video_id]

            if not relevant_video(video, discovery):
                rejected.add(video_id)
                continue

            append_jsonl(
                SOURCE,
                {
                    "source": SOURCE,
                    "record_type": "video",
                    "video_id": video_id,
                    "fetched_at": utc_now_iso(),
                    **discovery,
                    "raw": video,
                },
                prefix="videos",
            )
            seen.add(video_id)  # AFTER the JSONL append
            tracked[video_id] = video.get("snippet", {}).get(
                "publishedAt", ""
            )
            saved += 1

    # Recover tracking if a prior run saved a video but stopped before
    # the tracking file was written: new videos enter tracking immediately.
    save_tracked(tracked)
    return saved


def collect_comments(session, video_id, seen, max_pages):
    """Collect newest top-level comments, following page tokens."""
    token = None
    saved = 0

    for _ in range(max_pages):
        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": 100,
            "order": "time",
        }
        if token:
            params["pageToken"] = token

        try:
            result = get_json(session, "commentThreads", **params)
        except APIError as exc:
            if "reason=commentsDisabled" in str(exc):
                log.info("comments disabled for video %s", video_id)
                return saved
            raise

        for thread in result.get("items", []):
            top_comment = (
                thread.get("snippet", {}).get("topLevelComment", {})
            )
            comment_id = top_comment.get("id")

            if not comment_id or comment_id in seen:
                continue

            append_jsonl(
                SOURCE,
                {
                    "source": SOURCE,
                    "record_type": "top_level_comment",
                    "video_id": video_id,
                    "comment_id": comment_id,
                    "fetched_at": utc_now_iso(),
                    "raw": thread,
                },
                prefix="comments",
            )
            seen.add(comment_id)  # AFTER the JSONL append
            saved += 1

        token = result.get("nextPageToken")
        if not token:
            break

    return saved


def run(include_search, max_videos, comment_pages):
    if not os.getenv("YOUTUBE_API_KEY"):
        raise RuntimeError("YOUTUBE_API_KEY is missing from code/.env")
    if not UPLOADS_PLAYLISTS:
        raise RuntimeError("Add one verified uploads playlist ID first")

    started = time.monotonic()
    session = requests.Session()
    video_seen = SeenSet(SOURCE, "seen_video_ids.txt")
    rejected = SeenSet(SOURCE, "seen_irrelevant_video_ids.txt")
    comment_seen = SeenSet(SOURCE, "seen_comment_ids.txt")
    tracked = load_tracked()

    discoveries = discover_uploads(session)
    if include_search:
        discoveries.update(discover_search(session))

    new_videos = save_new_videos(
    session, discoveries, video_seen, rejected, tracked
)

    # Revisit recently published videos, including those found in
    # previous runs. A bounded list keeps daily quota manageable.
    recent_ids = sorted(
        tracked,
        key=lambda video_id: tracked[video_id],
        reverse=True,
    )[:max_videos]

    new_comments = 0
    errors = 0
    for video_id in recent_ids:
        try:
            new_comments += collect_comments(
                session, video_id, comment_seen, comment_pages
            )
        except APIError as exc:
            errors += 1
            log.warning("video %s: %s", video_id, exc)
            if "reason=quotaExceeded" in str(exc):
                break

    log.info(
        "round done: discovered=%d new_videos=%d tracked_checked=%d "
        "new_comments=%d errors=%d "
"seen_videos=%d seen_comments=%d took=%.0fs",
        len(discoveries),
        new_videos,
        len(recent_ids),
        new_comments,
        errors,
        len(video_seen),
        len(comment_seen),
        time.monotonic() - started,
    )


def main():
    parser = argparse.ArgumentParser(description="Collect YouTube data.")
    parser.add_argument(
        "--search",
        action="store_true",
        help="also run the costly OpenAI/Anthropic keyword searches",
    )
    parser.add_argument(
        "--max-videos", type=int, default=30,
        help="recent videos to check for comments per run",
    )
    parser.add_argument(
        "--comment-pages", type=int, default=3,
        help="maximum comment pages per video per run",
    )
    args = parser.parse_args()

    try:
        run(args.search, args.max_videos, args.comment_pages)
    except Exception:
        log.exception("round FAILED")
        raise


if __name__ == "__main__":
    main()