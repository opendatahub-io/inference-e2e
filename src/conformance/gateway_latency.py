"""Compare client-observed chat TTFT on two routes to the same llm-d backend."""

from __future__ import annotations

import argparse
import json
import math
import os
import ssl
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from statistics import median
from time import perf_counter
from uuid import uuid4

import httpx

from conformance.client import LLMClient

ROUTES = ("praxis", "envoy")
SHORT_PROMPT = "List the numbers from one to twenty."
LONG_PROMPT = (
    "Read this context, then answer the question at the end.\n"
    + "A quick brown fox jumps over the lazy dog. " * 650
    + "\nQuestion: What animal jumped? Answer briefly."
)


def _sse_data(lines: Iterable[str]) -> Iterator[str]:
    data = []
    for line in lines:
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
            continue
        field, _, value = line.partition(":")
        if field == "data":
            data.append(value.removeprefix(" "))
    if data:
        raise ValueError("incomplete SSE event at EOF")


def _read_stream(response: httpx.Response, start: float, *, max_tokens: int) -> dict:
    response.raise_for_status()
    media_types = response.headers.get_list("content-type")
    if (
        response.status_code != 200
        or not media_types
        or any(value.partition(";")[0].strip().lower() != "text/event-stream" for value in media_types)
    ):
        raise ValueError("expected HTTP 200 with a text/event-stream response")

    first_text = done = usage = completion_id = None
    finished = False
    for data in _sse_data(response.iter_lines()):
        if done is not None:
            raise ValueError("data received after [DONE]")
        if data == "[DONE]":
            done = perf_counter()
            continue

        try:
            chunk = json.loads(data)
        except ValueError as exc:
            raise ValueError("invalid SSE JSON") from exc
        if not isinstance(chunk, dict) or chunk.get("object") != "chat.completion.chunk" or "error" in chunk:
            raise ValueError("expected a chat completion chunk")
        chunk_id = chunk.get("id")
        if not isinstance(chunk_id, str) or not chunk_id or (completion_id is not None and chunk_id != completion_id):
            raise ValueError("missing or inconsistent chat completion ID")
        completion_id = chunk_id

        choices = chunk.get("choices")
        if choices == [] and finished and usage is None and isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
            continue
        if finished or not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("expected choice 0 followed by one final usage chunk")
        choice = choices[0]
        delta = choice.get("delta")
        if type(choice.get("index")) is not int or choice["index"] != 0 or not isinstance(delta, dict):
            raise ValueError("invalid choice index or delta")
        content = delta.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("expected text in delta.content")
        if content and first_text is None:
            first_text = perf_counter()
        reason = choice.get("finish_reason")
        if reason is not None:
            if reason not in ("stop", "length"):
                raise ValueError("unexpected chat finish reason")
            finished = True

    if first_text is None or not finished or usage is None or done is None:
        raise ValueError("incomplete chat stream: expected text, finish reason, usage, and [DONE]")
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if any(type(value) is not int or value <= 0 for value in (prompt_tokens, completion_tokens)):
        raise ValueError("missing or invalid prompt/completion token counts")
    if completion_tokens > max_tokens:
        raise ValueError(f"reported {completion_tokens} completion tokens, exceeding the requested cap of {max_tokens}")
    details = usage.get("prompt_tokens_details")
    cached_tokens = details.get("cached_tokens") if isinstance(details, dict) else None
    if cached_tokens is not None and (type(cached_tokens) is not int or not 0 <= cached_tokens <= prompt_tokens):
        raise ValueError("invalid cached token count")
    return {
        "ttft_ms": (first_text - start) * 1000,
        "done_ms": (done - start) * 1000,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "response_id": response.headers.get("x-request-id"),
    }


def _measure(client: LLMClient, model: str, prompt: str, max_tokens: int, cold_prefill: bool) -> dict:
    request_id = uuid4().hex
    cache_salt = token_urlsafe(32) if cold_prefill else None
    start = perf_counter()
    try:
        with client.stream_chat(
            model, prompt, max_tokens=max_tokens, request_id=request_id, cache_salt=cache_salt
        ) as r:
            return {"request_id": request_id, **_read_stream(r, start, max_tokens=max_tokens)}
    except httpx.HTTPStatusError as exc:
        error = f"HTTP {exc.response.status_code}"
    except httpx.RequestError as exc:
        error = type(exc).__name__
    except ValueError as exc:
        error = str(exc)
    return {"request_id": request_id, "error": error}


def _pair(
    clients: dict[str, LLMClient],
    models: dict[str, str],
    prompt: str,
    max_tokens: int,
    index: int,
    cold: bool,
    expected_tokens: int | None,
    *,
    warmup: bool = False,
) -> dict:
    order = ROUTES if index % 2 == 0 else ROUTES[::-1]
    samples = {route: _measure(clients[route], models[route], prompt, max_tokens, cold) for route in order}
    pair = {"order": order, "samples": samples}
    if any("error" in sample for sample in samples.values()):
        pair["error"] = "one or both routes failed"
    elif samples["praxis"]["prompt_tokens"] != samples["envoy"]["prompt_tokens"]:
        pair["error"] = "routes reported different prompt token counts"
    elif expected_tokens is not None and samples["praxis"]["prompt_tokens"] != expected_tokens:
        pair["error"] = f"prompt token count differs from the expected {expected_tokens}"
    elif cold and any(sample["cached_tokens"] for sample in samples.values()):
        pair["error"] = "a long request reused cached prompt tokens despite its fresh cache salt"
    elif not cold and not warmup:
        praxis_cached = samples["praxis"]["cached_tokens"]
        envoy_cached = samples["envoy"]["cached_tokens"]
        if praxis_cached is None or envoy_cached is None:
            if praxis_cached or envoy_cached:
                pair["cache_comparison_warning"] = (
                    "one route reported a cache hit and the other omitted its cache count"
                )
        elif praxis_cached != envoy_cached:
            pair["error"] = "short requests reported different cached prompt token counts"
    return pair


def _summary(pairs: list[dict]) -> dict:
    complete = [pair["samples"] for pair in pairs if "error" not in pair]
    summary = {"complete_pairs": len(complete), "failed_pairs": len(pairs) - len(complete)}
    if complete:
        for route in ROUTES:
            timings = sorted(samples[route]["ttft_ms"] for samples in complete)
            summary[route] = {"p50_ms": median(timings), "p95_ms": timings[math.ceil(0.95 * len(timings)) - 1]}
        summary["p95_increase_ms"] = summary["praxis"]["p95_ms"] - summary["envoy"]["p95_ms"]
        summary["median_paired_delta_ms"] = median(
            samples["praxis"]["ttft_ms"] - samples["envoy"]["ttft_ms"] for samples in complete
        )
    return summary


def _profile(
    clients: dict[str, LLMClient], models: dict[str, str], args: argparse.Namespace, prompt: str, *, cold: bool
) -> dict:
    count = args.long_pairs if cold else args.short_pairs
    expected_tokens = args.expected_long_prompt_tokens if cold else None
    warmup = _pair(clients, models, prompt, args.max_tokens, 1, cold, expected_tokens, warmup=True)
    pairs = []
    if "error" not in warmup:
        for index in range(count):
            pairs.append(_pair(clients, models, prompt, args.max_tokens, index, cold, expected_tokens))

    summary = _summary(pairs)
    complete = summary["complete_pairs"] == count
    cache_verified = (
        cold and complete and all(sample["cached_tokens"] == 0 for pair in pairs for sample in pair["samples"].values())
    )
    if not complete:
        status = "failed"
    elif args.max_p95_increase_ms is None:
        status = "measured"
    elif summary["p95_increase_ms"] > args.max_p95_increase_ms:
        status = "failed"
    elif (cold and not cache_verified) or any("cache_comparison_warning" in pair for pair in pairs):
        status = "unverified"
    else:
        status = "passed"
    profile = {
        "status": status,
        "prompt_sha256": sha256(prompt.encode()).hexdigest(),
        "requested_pairs": count,
        "warmup": warmup,
        "pairs": pairs,
        "summary": summary,
    }
    if cold:
        profile["cold_prefill_verified"] = cache_verified
    return profile


def _route(value: str) -> str:
    try:
        url = httpx.URL(value)
    except httpx.InvalidURL as exc:
        raise argparse.ArgumentTypeError("invalid gateway URL") from exc
    if url.scheme not in ("http", "https") or not url.host or url.userinfo or url.query or url.fragment:
        raise argparse.ArgumentTypeError(
            "gateway URL must be an HTTP(S) base URL without credentials, query, or fragment"
        )
    return str(url).rstrip("/")


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare TTFT through Praxis and Envoy+GIE on a shared llm-d backend")
    parser.add_argument("--praxis-url", required=True, type=_route, help="Praxis OpenAI base URL")
    parser.add_argument("--envoy-url", required=True, type=_route, help="Envoy+GIE OpenAI base URL")
    parser.add_argument("--model", help="Default model alias for both routes")
    parser.add_argument("--praxis-model", help="Override the model alias sent to Praxis")
    parser.add_argument("--envoy-model", help="Override the model alias sent to Envoy")
    parser.add_argument("--short-prompt", default=SHORT_PROMPT)
    parser.add_argument("--long-prompt-file", type=Path, help="Override the cold-prefill prompt with a UTF-8 file")
    parser.add_argument("--expected-long-prompt-tokens", type=_positive_int)
    parser.add_argument("--short-pairs", type=_positive_int, default=20)
    parser.add_argument("--long-pairs", type=_positive_int, default=8)
    parser.add_argument("--max-tokens", type=_positive_int, default=48)
    parser.add_argument("--timeout", type=_positive_int, default=120, help="HTTP timeout in seconds")
    parser.add_argument("--max-p95-increase-ms", type=float, help="Allowed Praxis minus Envoy p95 for each workload")
    parser.add_argument("--ca-bundle", type=Path, help="PEM CA bundle for gateways with private certificates")
    parser.add_argument("--build-info", type=Path, help="JSON object describing the release, pool and image digests")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path instead of stdout")
    args = parser.parse_args(argv)
    if args.praxis_url == args.envoy_url:
        parser.error("Praxis and Envoy URLs must be different")
    models = {
        "praxis": args.praxis_model if args.praxis_model is not None else args.model,
        "envoy": args.envoy_model if args.envoy_model is not None else args.model,
    }
    if any(model is None or not model.strip() for model in models.values()):
        parser.error("each route needs a model alias from --model or its route-specific model option")
    budget = args.max_p95_increase_ms
    if budget is not None and (not math.isfinite(budget) or budget < 0):
        parser.error("--max-p95-increase-ms must be a finite nonnegative number")
    try:
        long_prompt = args.long_prompt_file.read_text(encoding="utf-8") if args.long_prompt_file else LONG_PROMPT
        build_info = json.loads(args.build_info.read_text(encoding="utf-8")) if args.build_info else {}
        verify = ssl.create_default_context(cafile=str(args.ca_bundle)) if args.ca_bundle else True
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not long_prompt.strip() or not args.short_prompt.strip():
        parser.error("both prompts must be nonempty")
    if not isinstance(build_info, dict):
        parser.error("--build-info must contain a JSON object")

    urls = {"praxis": args.praxis_url, "envoy": args.envoy_url}
    started_at = datetime.now(UTC).isoformat()
    with ExitStack() as stack:
        clients = {}
        for route, url in urls.items():
            client = LLMClient(url, os.getenv(f"{route.upper()}_BEARER_TOKEN", ""), args.timeout, verify=verify)
            stack.callback(client.close)
            clients[route] = client
        profiles = {
            "short": _profile(clients, models, args, args.short_prompt, cold=False),
            "long": _profile(clients, models, args, long_prompt, cold=True),
        }

    report = {
        "started_at": started_at,
        "model": args.model,
        "route_models": models,
        "routes": urls,
        "build_info": build_info,
        "max_tokens": args.max_tokens,
        "expected_long_prompt_tokens": args.expected_long_prompt_tokens,
        "max_p95_increase_ms": budget,
        "profiles": profiles,
    }
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return int(any(profile["status"] not in ("measured", "passed") for profile in profiles.values()))


if __name__ == "__main__":
    raise SystemExit(main())
