from __future__ import annotations

import json
from collections import Counter

import httpx
import pytest

from conformance import gateway_latency


def _event(choices, **fields):
    chunk = {"object": "chat.completion.chunk", "id": "test-completion", "choices": choices, **fields}
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


def _events(prompt_tokens=16, cached_tokens=0, completion_tokens=1):
    usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return [
        _event([{"index": 0, "delta": {"role": "assistant", "content": ""}}]),
        _event([{"index": 0, "delta": {"content": "hello"}}]),
        _event([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
        _event([], usage=usage),
        b"data: [DONE]\n\n",
    ]


class TimedStream(httpx.SyncByteStream):
    def __init__(self, clock, events, ttft_ms):
        self.clock = clock
        self.events = events
        self.ttft_ms = ttft_ms

    def __iter__(self):
        for index, event in enumerate(self.events):
            if index == 1:
                self.clock[0] += self.ttft_ms / 1000
            if index == len(self.events) - 1:
                self.clock[0] += 0.040
            yield event


def _mock_gateways(monkeypatch, *, fault=None, models=None):
    clock = [0.0]
    requests = []
    request_counts = Counter()
    monkeypatch.setattr(gateway_latency, "perf_counter", lambda: clock[0])

    def handle(request):
        body = json.loads(request.content)
        long = "cache_salt" in body
        praxis = request.url.host == "praxis.example"
        requests.append((request, body))
        request_key = (request.url.host, long)
        request_counts[request_key] += 1
        request_number = request_counts[request_key]
        if models and body["model"] != models[request.url.host]:
            return httpx.Response(404)
        if fault == "http" and not praxis:
            return httpx.Response(429)
        prompt_tokens = 6530 if long else 16
        if fault == "tokens" and long and not praxis:
            prompt_tokens += 1
        cached_tokens = 0
        if fault == "cache" and long:
            cached_tokens = 64
        if fault == "missing_cache_telemetry" and long and not praxis:
            cached_tokens = None
        if fault == "short_cache_mismatch" and not long and not praxis and request_number in (1, 3):
            cached_tokens = prompt_tokens
        if fault == "short_cache_unverified" and not long and request_number == 3:
            cached_tokens = None if praxis else prompt_tokens
        completion_tokens = 1 if praxis else body["max_tokens"]
        if fault == "completion_cap" and not praxis:
            completion_tokens += 1
        events = _events(prompt_tokens, cached_tokens=cached_tokens, completion_tokens=completion_tokens)
        if fault == "truncated" and not praxis:
            events.pop()
        if fault == "measured_missing_usage" and not long and not praxis and request_number == 3:
            del events[-2]
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=TimedStream(clock, events, ttft_ms=20 if praxis else 10),
        )

    client_class = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client_class(transport=httpx.MockTransport(handle), **kwargs))
    return requests


def _run(output, *extra, model="shared-model"):
    code = gateway_latency.main(
        [
            "--praxis-url",
            "https://praxis.example/maas",
            "--envoy-url",
            "https://envoy.example/namespace/service",
            "--short-pairs",
            "2",
            "--long-pairs",
            "2",
            "--expected-long-prompt-tokens",
            "6530",
            "--output",
            str(output),
            *(("--model", model) if model is not None else ()),
            *extra,
        ]
    )
    return code, json.loads(output.read_text())


def test_compare_alternates_routes_and_measures_first_text(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAXIS_BEARER_TOKEN", "praxis-test-token")
    monkeypatch.setenv("ENVOY_BEARER_TOKEN", "envoy-test-token")
    requests = _mock_gateways(monkeypatch)
    output = tmp_path / "report.json"
    code, report = _run(output)

    assert code == 0
    assert len(requests) == 12  # two warm-up requests and four measured requests per workload
    assert report["route_models"] == {"praxis": "shared-model", "envoy": "shared-model"}
    assert report["profiles"]["long"]["cold_prefill_verified"] is True
    for profile in report["profiles"].values():
        assert profile["status"] == "measured"
        assert profile["summary"]["complete_pairs"] == 2
        assert profile["summary"]["p95_increase_ms"] == pytest.approx(10)
        assert profile["summary"]["praxis"]["p50_ms"] == pytest.approx(20)
        assert profile["summary"]["envoy"]["p95_ms"] == pytest.approx(10)
        assert [pair["order"] for pair in profile["pairs"]] == [["praxis", "envoy"], ["envoy", "praxis"]]
        pair = profile["pairs"][0]["samples"]
        stream = pair["praxis"]
        assert stream["ttft_ms"] == pytest.approx(20)
        assert stream["done_ms"] == pytest.approx(60)
        assert stream["completion_tokens"] == 1
        assert pair["envoy"]["completion_tokens"] == 48
    assert {request.url.path for request, _ in requests} == {
        "/maas/v1/chat/completions",
        "/namespace/service/v1/chat/completions",
    }
    for request, _ in requests:
        expected = "Bearer praxis-test-token" if request.url.host == "praxis.example" else "Bearer envoy-test-token"
        assert request.headers["authorization"] == expected
    assert all(body["model"] == "shared-model" and body["stream"] for _, body in requests)
    for (_, first), (_, second) in zip(requests[::2], requests[1::2], strict=True):
        assert {key: value for key, value in first.items() if key != "cache_salt"} == {
            key: value for key, value in second.items() if key != "cache_salt"
        }
    assert len({request.headers["x-request-id"] for request, _ in requests}) == len(requests)
    assert all("cache_salt" not in body for _, body in requests[:6])
    assert len({body["cache_salt"] for _, body in requests[6:]}) == 6
    assert "test-token" not in output.read_text()
    assert "quick brown fox" not in output.read_text()


def test_compare_omits_authorization_for_a_route_without_a_token(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAXIS_BEARER_TOKEN", "praxis-test-token")
    monkeypatch.delenv("ENVOY_BEARER_TOKEN", raising=False)
    requests = _mock_gateways(monkeypatch)

    code, _ = _run(tmp_path / "report.json")

    assert code == 0
    for request, _ in requests:
        expected = "Bearer praxis-test-token" if request.url.host == "praxis.example" else None
        assert request.headers.get("authorization") == expected


@pytest.mark.parametrize("shared_model", [None, "engine-model"])
def test_compare_uses_the_model_alias_for_each_route(monkeypatch, tmp_path, shared_model):
    _mock_gateways(monkeypatch, models={"praxis.example": "maas-alias", "envoy.example": "engine-model"})
    options = ["--praxis-model", "maas-alias"]
    if shared_model is None:
        options.extend(["--envoy-model", "engine-model"])

    code, report = _run(tmp_path / "report.json", *options, model=shared_model)

    assert code == 0
    assert report["route_models"] == {"praxis": "maas-alias", "envoy": "engine-model"}


@pytest.mark.parametrize(
    ("budget", "status", "code"),
    [
        ([], "measured", 0),
        (["--max-p95-increase-ms", "11"], "unverified", 1),
    ],
)
def test_compare_preserves_timings_when_cache_telemetry_is_missing(monkeypatch, tmp_path, budget, status, code):
    _mock_gateways(monkeypatch, fault="missing_cache_telemetry")

    result, report = _run(tmp_path / "report.json", *budget)

    assert result == code
    long = report["profiles"]["long"]
    assert long["status"] == status
    assert long["cold_prefill_verified"] is False
    assert long["summary"]["complete_pairs"] == 2
    assert long["summary"]["p95_increase_ms"] == pytest.approx(10)
    assert long["pairs"][0]["samples"]["envoy"]["cached_tokens"] is None
    assert long["pairs"][0]["samples"]["praxis"]["cached_tokens"] == 0


@pytest.mark.parametrize(("budget", "status", "code"), [(9, "failed", 1), (11, "passed", 0)])
def test_compare_applies_only_a_supplied_budget(monkeypatch, tmp_path, budget, status, code):
    _mock_gateways(monkeypatch)
    result, report = _run(tmp_path / "report.json", "--max-p95-increase-ms", str(budget))
    assert result == code
    assert all(profile["status"] == status for profile in report["profiles"].values())


def test_compare_excludes_measured_short_pairs_with_different_cached_token_counts(monkeypatch, tmp_path):
    _mock_gateways(monkeypatch, fault="short_cache_mismatch")

    code, report = _run(tmp_path / "report.json", "--max-p95-increase-ms", "11")

    assert code == 1
    short = report["profiles"]["short"]
    assert short["status"] == "failed"
    assert short["warmup"]["samples"]["envoy"]["cached_tokens"] == 16
    assert "error" not in short["warmup"]
    assert short["summary"]["complete_pairs"] == 1
    assert short["summary"]["failed_pairs"] == 1
    assert short["summary"]["p95_increase_ms"] == pytest.approx(10)
    mismatch = short["pairs"][1]
    assert "different cached prompt token counts" in mismatch["error"]
    assert mismatch["samples"]["praxis"]["cached_tokens"] == 0
    assert mismatch["samples"]["envoy"]["cached_tokens"] == 16
    assert mismatch["samples"]["envoy"]["ttft_ms"] == pytest.approx(10)
    assert mismatch["samples"]["praxis"]["ttft_ms"] == pytest.approx(20)


@pytest.mark.parametrize(
    ("budget", "status", "exit_code"),
    [
        ([], "measured", 0),
        (["--max-p95-increase-ms", "11"], "unverified", 1),
        (["--max-p95-increase-ms", "9"], "failed", 1),
    ],
)
def test_compare_preserves_short_timings_when_only_one_route_reports_a_cache_hit(
    monkeypatch, tmp_path, budget, status, exit_code
):
    _mock_gateways(monkeypatch, fault="short_cache_unverified")

    code, report = _run(tmp_path / "report.json", *budget)

    assert code == exit_code
    short = report["profiles"]["short"]
    assert short["status"] == status
    assert short["summary"]["complete_pairs"] == 2
    assert short["summary"]["failed_pairs"] == 0
    assert short["summary"]["p95_increase_ms"] == pytest.approx(10)
    pair = short["pairs"][1]
    assert "cache_comparison_warning" in pair
    assert pair["samples"]["praxis"]["cached_tokens"] is None
    assert pair["samples"]["envoy"]["cached_tokens"] == 16
    assert pair["samples"]["praxis"]["ttft_ms"] == pytest.approx(20)
    assert pair["samples"]["envoy"]["ttft_ms"] == pytest.approx(10)


def test_compare_preserves_valid_timings_when_a_measured_stream_omits_usage(monkeypatch, tmp_path):
    _mock_gateways(monkeypatch, fault="measured_missing_usage")

    code, report = _run(tmp_path / "report.json", "--max-p95-increase-ms", "11")

    assert code == 1
    short = report["profiles"]["short"]
    assert short["status"] == "failed"
    assert "error" not in short["warmup"]
    assert short["summary"]["complete_pairs"] == 1
    assert short["summary"]["failed_pairs"] == 1
    assert short["summary"]["p95_increase_ms"] == pytest.approx(10)
    assert short["pairs"][0]["samples"]["envoy"]["ttft_ms"] == pytest.approx(10)
    assert "expected text, finish reason, usage, and [DONE]" in short["pairs"][1]["samples"]["envoy"]["error"]


@pytest.mark.parametrize(
    ("fault", "profile", "error"),
    [
        ("http", "short", "HTTP 429"),
        ("truncated", "short", "incomplete chat stream"),
        ("tokens", "long", "different prompt token counts"),
        ("cache", "long", "reused cached prompt tokens"),
        ("completion_cap", "short", "reported 49 completion tokens, exceeding the requested cap of 48"),
    ],
)
def test_compare_reports_invalid_runs(monkeypatch, tmp_path, fault, profile, error):
    _mock_gateways(monkeypatch, fault=fault)
    code, report = _run(tmp_path / "report.json")
    assert code == 1
    failed = report["profiles"][profile]
    assert failed["status"] == "failed"
    assert failed["summary"]["complete_pairs"] == 0
    assert error in json.dumps(failed["warmup"])
