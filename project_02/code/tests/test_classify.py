import json

import pytest
from conftest import read_jsonl, write_jsonl

from classify import (
    HTTP_RETRIES,
    build_request,
    classify_day,
    make_sender,
    parse_labels,
    prompt_version,
    retry_wait,
)

PROMPT = "Label each post."


def answer(pairs, cost=0.002, reasoning=0):
    """A fake OpenRouter response for the given (openai, anthropic) pairs."""
    labels = [{"id": i + 1, "openai": o, "anthropic": a} for i, (o, a) in enumerate(pairs)]
    return {"model": "m/x-2026", "provider": "ProvA",
            "choices": [{"message": {"content": json.dumps({"labels": labels})}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 80, "cost": cost,
                      "completion_tokens_details": {"reasoning_tokens": reasoning}}}


class FakeAPI:
    """Returns queued responses in order and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, payload):
        self.requests.append(payload)
        return self.responses.pop(0)


def test_request_pins_provider_and_turns_reasoning_off():
    req = build_request([{"text": "hi", "context": "t"}], "m/x", "ProvA", PROMPT)
    assert req["provider"] == {"only": ["ProvA"], "allow_fallbacks": False}
    assert req["reasoning"] == {"enabled": False}
    assert req["temperature"] == 0
    assert json.loads(req["messages"][1]["content"]) == \
        {"posts": [{"id": 1, "text": "hi", "context": "t"}]}


def test_parse_labels_accepts_code_fences_and_any_order():
    content = '```json\n{"labels": [{"id": 2, "openai": "positive", "anthropic": "neutral"},' \
              ' {"id": 1, "openai": "not_about", "anthropic": "negative"}]}\n```'
    assert parse_labels(content, 2) == [("not_about", "negative"), ("positive", "neutral")]


@pytest.mark.parametrize("content", [
    "not json",
    '{"labels": [{"id": 1, "openai": "positive", "anthropic": "neutral"}]}',  # one missing
    ('{"labels": [{"id": 1, "openai": "great", "anthropic": "neutral"},'
     ' {"id": 2, "openai": "positive", "anthropic": "neutral"}]}'),  # unknown label
])
def test_parse_labels_rejects_bad_answers(content):
    with pytest.raises(ValueError):
        parse_labels(content, 2)


def test_prompt_version_changes_with_text():
    assert prompt_version("v1", "a") != prompt_version("v1", "b")
    assert prompt_version("v1", "a").startswith("v1-")


def selected(n):
    return [{"post_id": f"p{i}", "source": "bluesky", "stratum": "all", "weight": 1.0,
             "text": f"post {i}", "context": ""} for i in range(n)]


def run(tmp_path, api, **kw):
    return classify_day("bluesky", "2026-10-20", tmp_path / "sel", tmp_path / "lab",
                        model="m/x", provider="ProvA", prompt=PROMPT, version="v1-abc",
                        send=api, batch_size=2, **kw)


def test_labels_every_post_and_stores_model_details(tmp_path):
    write_jsonl(tmp_path / "sel" / "bluesky" / "2026-10-20.jsonl", selected(3))
    api = FakeAPI(answer([("positive", "not_about"), ("neutral", "neutral")]),
                  answer([("negative", "positive")], cost=0.001))

    stats = run(tmp_path, api)

    rows = read_jsonl(tmp_path / "lab" / "bluesky" / "2026-10-20.jsonl")
    assert [(r["post_id"], r["openai"], r["anthropic"]) for r in rows] == [
        ("p0", "positive", "not_about"), ("p1", "neutral", "neutral"),
        ("p2", "negative", "positive")]
    assert rows[0]["model"] == "m/x" and rows[0]["model_reported"] == "m/x-2026"
    assert rows[0]["provider"] == "ProvA" and rows[0]["prompt_version"] == "v1-abc"
    assert rows[0]["cost"] == pytest.approx(0.001)  # batch cost split over its posts
    assert stats["labelled"] == 3 and stats["cost"] == pytest.approx(0.003)


def test_rerun_skips_labelled_posts(tmp_path):
    write_jsonl(tmp_path / "sel" / "bluesky" / "2026-10-20.jsonl", selected(2))
    run(tmp_path, FakeAPI(answer([("positive", "neutral"), ("neutral", "neutral")])))

    api = FakeAPI()
    stats = run(tmp_path, api)

    assert api.requests == [] and stats["todo"] == 0


def test_malformed_answer_is_retried_then_left_for_next_run(tmp_path):
    write_jsonl(tmp_path / "sel" / "bluesky" / "2026-10-20.jsonl", selected(2))
    bad = {"model": "m/x", "provider": "ProvA", "usage": {"cost": 0.001},
           "choices": [{"message": {"content": "sorry"}}]}
    api = FakeAPI(bad, bad)

    stats = run(tmp_path, api)

    assert len(api.requests) == 2
    assert stats["failed_batches"] == 1 and stats["labelled"] == 0
    assert stats["cost"] == pytest.approx(0.002)  # failed attempts still cost money
    assert not (tmp_path / "lab" / "bluesky" / "2026-10-20.jsonl").exists()


def test_max_batches_caps_spending(tmp_path):
    write_jsonl(tmp_path / "sel" / "bluesky" / "2026-10-20.jsonl", selected(4))
    api = FakeAPI(answer([("neutral", "neutral")] * 2))

    stats = run(tmp_path, api, max_batches=1)

    assert len(api.requests) == 1 and stats["labelled"] == 2 and stats["todo"] == 4


class Overloaded(Exception):
    """Stands in for a 429 that is still there after all HTTP retries."""


def failing(*ok_or_fail):
    """A send() that answers or raises in the given order ('ok' / 'fail')."""
    script = list(ok_or_fail)
    calls = []

    def send(payload):
        calls.append(payload)
        if script.pop(0) == "fail":
            raise Overloaded("429 Too Many Requests")
        return answer([("neutral", "neutral")] * 2)
    return send, calls


def test_day_stops_after_three_failed_batches_in_a_row(tmp_path):
    write_jsonl(tmp_path / "sel" / "bluesky" / "2026-10-20.jsonl", selected(10))  # 5 batches
    send, calls = failing("fail", "fail", "fail", "ok", "ok")

    stats = run(tmp_path, send)

    assert len(calls) == 3  # gave up; the rest waits for the next run
    assert stats["failed_batches"] == 3 and stats["stopped_early"]


def test_a_good_batch_resets_the_failure_count(tmp_path):
    write_jsonl(tmp_path / "sel" / "bluesky" / "2026-10-20.jsonl", selected(10))
    send, calls = failing("fail", "fail", "ok", "fail", "fail")

    stats = run(tmp_path, send)

    assert len(calls) == 5 and stats["labelled"] == 2 and not stats["stopped_early"]


def test_rate_limit_waits_grow_and_are_capped():
    assert [retry_wait(a) for a in range(6)] == [10, 20, 40, 80, 120, 120]


class FakeResp:
    def __init__(self, status, body=None):
        self.status_code, self.body = status, body or {}

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class NetDown(Exception):
    """Stands in for requests.Timeout / ConnectionError."""


def scripted_post(*steps):
    """post() that raises NetDown for 'timeout' or returns FakeResp(status) for an int."""
    script = list(steps)

    def post(url, json, timeout):
        step = script.pop(0)
        if step == "timeout":
            raise NetDown("read timed out")
        return FakeResp(step, {"ok": True})
    return post


def test_network_timeouts_are_retried_with_the_same_backoff():
    waits = []
    send = make_sender(scripted_post("timeout", 503, "timeout", 200), (NetDown,), waits.append)
    assert send({}) == {"ok": True}
    assert waits == [retry_wait(0), retry_wait(1), retry_wait(2)]


def test_timeout_on_every_attempt_is_raised():
    waits = []
    send = make_sender(scripted_post(*["timeout"] * HTTP_RETRIES), (NetDown,), waits.append)
    with pytest.raises(NetDown):
        send({})
    assert len(waits) == HTTP_RETRIES - 1
