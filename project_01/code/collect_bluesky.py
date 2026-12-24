"""Bluesky collector. Run by cron every 5 minutes (see run_bluesky.sh).

Each run:
  1. get a login session: reuse the saved one, refresh it when the access
     token has expired, and only log in again (createSession) if that fails.
     Bluesky allows 300 logins/day, so logging in every run (288/day) would
     leave almost no margin.
  2. for each of the six shared search terms:
     GET app.bsky.feed.searchPosts?q={term}&sort=latest&since={last_run}&limit=100
     following the cursor until results run out, a page contains a post we
     already have, or --max-pages is reached. last_run is kept per term in
     search_state.json, minus a 5-minute overlap so nothing falls between runs.
  3. save each new raw post to ~/collector_data/bluesky/posts_YYYY-MM-DD.jsonl,
     tagged with the terms its text matches (word boundary, case-insensitive),
     then add its URI to the seen-set (so a crash never loses a post)

Backfill (run once by hand, never from cron):
  python collect_bluesky.py --backfill
searches the terms added after collection started (ChatGPT, Claude, Sam Altman,
Dario Amodei) from --start until now, in time windows, and saves to
backfill_YYYY-MM-DD.jsonl so the live posts_*.jsonl files keep their timeline.

Credentials (BSKY_HANDLE, BSKY_APP_PASSWORD) come from code/.env.
"""

import argparse
import base64
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

from common import SeenSet, append_jsonl, get_logger, source_dir, utc_now_iso

SOURCE = "bluesky"
API = "https://bsky.social/xrpc"
# Shared keyword list (proposal Section 1). The first two were the original terms;
# the other four were added on 2026-10-05 and are backfilled with --backfill.
TERMS = ("OpenAI", "Anthropic", "ChatGPT", "Claude", "Sam Altman", "Dario Amodei")
BACKFILL_TERMS = ("ChatGPT", "Claude", "Sam Altman", "Dario Amodei")
COLLECTION_START = "2026-09-28T03:00:00Z"  # first VM run
PAGE_LIMIT = 100
DEFAULT_MAX_PAGES = 10  # per term per run; bounds the first run and catch-up after outages
SINCE_OVERLAP = timedelta(minutes=5)  # re-ask for a little before the last run; seen-set drops repeats
TOKEN_MARGIN_SECONDS = 120  # refresh a little before the access token actually expires
HEADERS = {"User-Agent": "BU-CS415-team06-research-collector/1.0"}
HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

# Relevance rule: case-insensitive, word-boundary match for any term
TERM_PATTERNS = {
    term: re.compile(r"\b" + r"\s+".join(map(re.escape, term.split())) + r"\b", re.IGNORECASE)
    for term in TERMS
}

log = get_logger(SOURCE)


class APIError(Exception):
    """A Bluesky API error, with the XRPC error name when there is one."""


def call(session, method, endpoint, token=None, **kwargs):
    """Call one XRPC endpoint, with a short retry for rate limits and server errors."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for attempt in range(3):
        try:
            response = session.request(
                method, f"{API}/{endpoint}", headers=headers, timeout=30, **kwargs
            )
        except requests.RequestException as exc:
            if attempt == 2:
                raise APIError(f"{endpoint}: network error ({type(exc).__name__})") from None
            time.sleep(2 ** attempt)
            continue

        if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            # ratelimit-reset is a Unix time; wait for it, but never more than a minute
            reset = response.headers.get("ratelimit-reset")
            wait = 2 ** attempt
            if reset and reset.isdigit():
                wait = min(max(int(reset) - time.time(), 1), 60)
            time.sleep(wait)
            continue

        if not response.ok:
            try:
                reason = response.json().get("error", "unknown")
            except ValueError:
                reason = "unknown"
            raise APIError(f"{endpoint}: HTTP {response.status_code}, reason={reason}")

        return response.json()

    raise APIError(f"{endpoint}: request failed after retries")


def token_expiry(jwt):
    """Read the exp claim from a JWT without verifying it; 0 if unreadable."""
    try:
        payload = jwt.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return int(json.loads(base64.urlsafe_b64decode(payload))["exp"])
    except (IndexError, KeyError, ValueError):
        return 0


def write_json_atomic(path, data, private=False):
    temporary = path.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)  # a leftover file would keep its old permissions
    mode = 0o600 if private else 0o666  # set at creation, so tokens are never readable by others
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def read_json(path):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def session_path():
    return source_dir(SOURCE) / "session.json"


def save_session(auth):
    """Keep only the two tokens, written atomically and readable only by us."""
    write_json_atomic(
        session_path(),
        {"accessJwt": auth["accessJwt"], "refreshJwt": auth["refreshJwt"]},
        private=True,
    )


def get_access_token(session):
    """Return (access token, how we got it): saved, refreshed, or login."""
    saved = read_json(session_path())
    if saved:
        if token_expiry(saved["accessJwt"]) > time.time() + TOKEN_MARGIN_SECONDS:
            return saved["accessJwt"], "saved"
        try:
            auth = call(session, "POST", "com.atproto.server.refreshSession",
                        token=saved["refreshJwt"])
            save_session(auth)
            return auth["accessJwt"], "refreshed"
        except APIError as exc:
            log.warning("session refresh failed, logging in again: %s", exc)

    handle = os.getenv("BSKY_HANDLE")
    password = os.getenv("BSKY_APP_PASSWORD")
    if not handle or not password:
        raise RuntimeError("BSKY_HANDLE / BSKY_APP_PASSWORD are missing from code/.env")
    auth = call(session, "POST", "com.atproto.server.createSession",
                json={"identifier": handle, "password": password})
    save_session(auth)
    return auth["accessJwt"], "login"


def iso_z(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_iso(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def search_query(term):
    """Quote multi-word names so Bluesky matches the phrase, not either word."""
    return f'"{term}"' if " " in term else term


def matched_terms(post):
    text = post.get("record", {}).get("text") or ""
    return [term for term, pattern in TERM_PATTERNS.items() if pattern.search(text)]


def save_post(post, term, seen, mode, prefix):
    """Append one raw post, then mark it seen. Returns False if we already have it."""
    uri = post.get("uri")
    if not uri or uri in seen:
        return False
    matches = matched_terms(post)
    append_jsonl(
        SOURCE,
        {
            "source": SOURCE,
            "keyword": term,  # the search term that found it
            "matched_terms": matches,  # terms its text matches (proposal relevance rule)
            "relevant": bool(matches),
            "mode": mode,
            "uri": uri,
            "fetched_at": utc_now_iso(),
            "raw": post,
        },
        prefix=prefix,
    )
    seen.add(uri)  # AFTER the JSONL append
    return True


def search_pages(session, token, term, max_pages, since=None, until=None, stop_at_seen=None,
                 page_gap=0.0):
    """Yield pages of posts for one term, newest first, following the cursor."""
    cursor = None
    for _ in range(max_pages):
        params = {"q": search_query(term), "sort": "latest", "limit": PAGE_LIMIT}
        if since:
            params["since"] = since
        if until:
            params["until"] = until
        if cursor:
            params["cursor"] = cursor
        result = call(session, "GET", "app.bsky.feed.searchPosts", token=token, params=params)
        posts = result.get("posts", [])
        yield posts
        cursor = result.get("cursor")
        if not cursor or len(posts) < PAGE_LIMIT:
            return
        if stop_at_seen is not None and any(p.get("uri") in stop_at_seen for p in posts):
            return
        time.sleep(page_gap)


def run(max_pages):
    started = time.monotonic()
    run_started = datetime.now(timezone.utc)
    seen = SeenSet(SOURCE)
    state_path = source_dir(SOURCE) / "search_state.json"
    state = read_json(state_path) or {}
    session = requests.Session()
    session.headers.update(HEADERS)

    token, auth_mode = get_access_token(session)

    counts = {}
    pages = errors = 0
    for term in TERMS:
        # since = this term's last successful run, minus an overlap. A term with no
        # state yet starts from 10 minutes ago; its history comes from --backfill.
        last = parse_iso(state[term]) if term in state else run_started - timedelta(minutes=5)
        since = iso_z(last - SINCE_OVERLAP)
        saved = 0
        try:
            for posts in search_pages(session, token, term, max_pages, since=since,
                                      stop_at_seen=seen):
                pages += 1
                saved += sum(save_post(p, term, seen, "live", "posts") for p in posts)
        except APIError as exc:
            errors += 1
            log.warning("%s failed, will retry next run: %s", term, exc)
            counts[term] = saved
            continue  # keep the old since, so the next run covers this gap
        counts[term] = saved
        state[term] = iso_z(run_started)

    write_json_atomic(state_path, state)
    log.info(
        "round done: auth=%s %s pages=%d errors=%d seen_total=%d took=%.0fs",
        auth_mode,
        " ".join(f"new_{t.replace(' ', '')}={n}" for t, n in counts.items()),
        pages, errors, len(seen), time.monotonic() - started,
    )


def backfill(terms, start, end, window_hours, max_pages):
    """One-off historical search for terms added after collection began."""
    started = time.monotonic()
    seen = SeenSet(SOURCE)
    session = requests.Session()
    session.headers.update(HEADERS)
    windows = []
    t = start
    while t < end:
        windows.append((t, min(t + timedelta(hours=window_hours), end)))
        t += timedelta(hours=window_hours)
    log.info("backfill start: terms=%s %s -> %s (%d windows of %dh)",
             ",".join(terms), iso_z(start), iso_z(end), len(windows), window_hours)

    totals = {}
    for term in terms:
        saved = truncated = 0
        for w_start, w_end in windows:
            token, _ = get_access_token(session)  # refreshes if the backfill outlives a token
            w_saved = w_pages = 0
            try:
                for posts in search_pages(session, token, term, max_pages,
                                          since=iso_z(w_start), until=iso_z(w_end),
                                          page_gap=0.5):
                    w_pages += 1
                    w_saved += sum(save_post(p, term, seen, "backfill", "backfill") for p in posts)
            except APIError as exc:
                log.warning("backfill %s %s failed: %s", term, iso_z(w_start), exc)
            if w_pages >= max_pages:
                truncated += 1
                log.warning("backfill %s %s hit --max-pages=%d; rerun with smaller "
                            "--window-hours to get the rest", term, iso_z(w_start), max_pages)
            saved += w_saved
        totals[term] = saved
        log.info("backfill %s: saved=%d truncated_windows=%d", term, saved, truncated)

    log.info("backfill done: %s seen_total=%d took=%.0fs",
             " ".join(f"{t.replace(' ', '')}={n}" for t, n in totals.items()),
             len(seen), time.monotonic() - started)


def main():
    parser = argparse.ArgumentParser(
        description="Collect Bluesky posts about OpenAI and Anthropic.")
    parser.add_argument("--max-pages", type=int, default=None,
                        help="max result pages per term (default 10 live, 50 per window in backfill)")
    parser.add_argument("--backfill", action="store_true",
                        help="one-off historical search for the terms added later")
    parser.add_argument("--terms", nargs="+", default=list(BACKFILL_TERMS),
                        help="backfill only: terms to backfill (default: the four added terms)")
    parser.add_argument("--start", default=COLLECTION_START,
                        help="backfill only: start time, ISO UTC (default %(default)s)")
    parser.add_argument("--end", default=None,
                        help="backfill only: end time, ISO UTC (default: now)")
    parser.add_argument("--window-hours", type=int, default=6,
                        help="backfill only: hours per search window (default %(default)s)")
    args = parser.parse_args()
    try:
        if args.backfill:
            end = parse_iso(args.end) if args.end else datetime.now(timezone.utc)
            backfill(args.terms, parse_iso(args.start), end, args.window_hours,
                     args.max_pages or 50)
        else:
            run(args.max_pages or DEFAULT_MAX_PAGES)
    except Exception:
        log.exception("round FAILED")
        raise


if __name__ == "__main__":
    main()
