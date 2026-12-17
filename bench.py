"""Measure end-to-end output throughput of an OpenAI-compatible chat server."""

import argparse
import http.client as http
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit


PROMPT = (
    "Expedition {width}-{trial}-{slot}: Write a detailed 2000-word field journal about "
    "exploring an underground river. Describe the terrain and scientific discoveries."
)


def parse_usage(raw):
    try:
        reply = json.loads(raw)
        usage = reply["usage"]
        prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
        reason = reply["choices"][0]["finish_reason"]
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise ValueError("expected a chat completion with finish_reason and token usage") from exc
    if type(prompt) is not int or prompt < 0 or type(output) is not int or output <= 0:
        raise ValueError("invalid token usage or empty completion")
    if reason not in ("stop", "length"):
        raise ValueError("unexpected finish_reason; expected stop or length")
    return {"prompt_tokens": prompt, "completion_tokens": output, "finish_reason": reason}


def batch(args, width, trial):
    endpoint = urlsplit(args.base_url)
    client = http.HTTPSConnection if endpoint.scheme == "https" else http.HTTPConnection
    path = endpoint.path.rstrip("/") + "/chat/completions"
    gate = threading.Barrier(width, timeout=30)

    def generate(slot):
        prompt = PROMPT.format(width=width, trial=trial, slot=slot)
        body = json.dumps({
            "model": args.model, "max_tokens": args.max_tokens, "temperature": 0,
            "stream": False, "messages": [{"role": "user", "content": prompt}],
        })
        conn = client(endpoint.hostname, endpoint.port, timeout=args.timeout)
        try:
            gate.wait()
            start = time.perf_counter()
            conn.request("POST", path, body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"HTTP {response.status} from chat endpoint")
            raw = response.read()
            end = time.perf_counter()
        finally:
            conn.close()
        return start, end, {**parse_usage(raw), "latency_s": end - start}

    with ThreadPoolExecutor(max_workers=width) as pool:
        starts, ends, requests = zip(*pool.map(generate, range(width)))
    wall = max(ends) - min(starts)
    tokens = sum(r["completion_tokens"] for r in requests)
    return {"wall_s": wall, "completion_tokens": tokens,
            "aggregate_tok_s": tokens / wall, "requests": requests}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8888/v1")
    parser.add_argument("--model", required=True, help="served model ID")
    parser.add_argument("--max-tokens", type=int, default=512, help="per request (default: 512)")
    parser.add_argument("--repeats", type=int, default=3, help="batches per width (default: 3)")
    parser.add_argument("--timeout", type=int, default=300, help="socket timeout in seconds")
    args = parser.parse_args(argv)
    if min(args.max_tokens, args.repeats, args.timeout) < 1:
        parser.error("max-tokens, repeats and timeout must be positive")
    try:
        url = urlsplit(args.base_url)
        if (url.scheme not in ("http", "https") or not url.hostname or url.port == 0
                or url.username is not None or url.query or url.fragment):
            parser.error("use an HTTP(S) base URL without credentials, query or fragment")
        batch(args, 1, 0)  # Exclude one warmup request from all measured batches.
        results = []
        for width in (1, 2, 4):
            runs = [batch(args, width, i + 1) for i in range(args.repeats)]
            results.append({
                "concurrency": width,
                "median_aggregate_tok_s": statistics.median(r["aggregate_tok_s"] for r in runs),
                "runs": runs,
            })
    except (OSError, http.HTTPException, ValueError, threading.BrokenBarrierError) as exc:
        parser.exit(1, f"benchmark failed: {exc}\n")
    json.dump({
        "model": args.model, "max_tokens": args.max_tokens, "temperature": 0,
        "prompt_template": PROMPT, "warmup_requests": 1, "repeats": args.repeats,
        "metric": "completion tokens / batch wall seconds (including prefill and HTTP)",
        "results": results,
    }, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
