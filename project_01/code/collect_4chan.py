"""4chan /g/ collector. Run by cron every 10 minutes (see run_4chan.sh).

Each run:
  1. GET https://a.4cdn.org/g/archive.json  -> IDs of all archived /g/ threads
  2. keep only IDs not in the seen-set
  3. GET https://a.4cdn.org/g/thread/{id}.json for each new ID (>= 1.1 s apart)
  4. save the raw thread to ~/collector_data/4chan/threads_YYYY-MM-DD.jsonl,
     then add the ID to the seen-set (so a crash never loses a thread)

All threads are kept raw; filtering for OpenAI/Anthropic happens at analysis time.
"""

import argparse
import time

import requests

from common import SeenSet, append_jsonl, get_logger, utc_now_iso

SOURCE = "4chan"
BOARD = "g"
API = "https://a.4cdn.org"
REQUEST_GAP_SECONDS = 1.1  # 4chan API rule: no more than 1 request per second
DEFAULT_MAX_THREADS = 400  # per run; the rest are picked up on the next run
HEADERS = {"User-Agent": "BU-CS415-team06-research-collector/1.0"}

log = get_logger(SOURCE)


class Throttle:
    def __init__(self, gap):
        self.gap = gap
        self.last = 0.0

    def wait(self):
        sleep_for = self.gap - (time.monotonic() - self.last)
        if sleep_for > 0:
            time.sleep(sleep_for)
        self.last = time.monotonic()


def get_json(session, throttle, url):
    throttle.wait()
    resp = session.get(url, timeout=30)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def run(max_threads):
    started = time.monotonic()
    seen = SeenSet(SOURCE)
    session = requests.Session()
    session.headers.update(HEADERS)
    throttle = Throttle(REQUEST_GAP_SECONDS)

    archive = get_json(session, throttle, f"{API}/{BOARD}/archive.json") or []
    # archive.json is oldest-first; oldest threads drop out of the archive first
    new_ids = [tid for tid in archive if tid not in seen]
    todo = new_ids[:max_threads]

    saved = gone = errors = 0
    for tid in todo:
        try:
            thread = get_json(session, throttle, f"{API}/{BOARD}/thread/{tid}.json")
        except (requests.RequestException, ValueError) as e:
            errors += 1
            log.warning("thread %s failed, will retry next run: %s", tid, e)
            continue
        if thread is None:
            # deleted before we got to it; it will never come back
            gone += 1
            seen.add(tid)
            continue
        append_jsonl(
            SOURCE,
            {
                "source": SOURCE,
                "board": BOARD,
                "thread_id": tid,
                "fetched_at": utc_now_iso(),
                "raw": thread,
            },
            prefix="threads",
        )
        seen.add(tid)
        saved += 1

    log.info(
        "round done: archive=%d new=%d attempted=%d saved=%d gone=%d errors=%d "
        "left_for_next_run=%d seen_total=%d took=%.0fs",
        len(archive), len(new_ids), len(todo), saved, gone, errors,
        len(new_ids) - len(todo), len(seen), time.monotonic() - started,
    )


def main():
    parser = argparse.ArgumentParser(description="Collect archived 4chan /g/ threads.")
    parser.add_argument("--max-threads", type=int, default=DEFAULT_MAX_THREADS,
                        help="max threads to fetch this run (default %(default)s)")
    args = parser.parse_args()
    try:
        run(args.max_threads)
    except Exception:
        log.exception("round FAILED")
        raise


if __name__ == "__main__":
    main()
