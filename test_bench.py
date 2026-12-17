"""Offline checks: a loopback server requires all requests in a batch to overlap."""

import io
import json
import statistics
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import bench


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.gates = []
        for width in (1, 1, 1, 2, 2, 4, 4):
            self.gates.extend([threading.Barrier(width, timeout=5)] * width)
        self.status = 200
        test = self
        lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    test.calls.append((self.path, body))
                    gate = test.gates.pop(0)
                slot = gate.wait()
                self.send_response(test.status)
                self.end_headers()
                self.wfile.write(json.dumps({
                    "choices": [{"finish_reason": "stop", "message": {"content": "private"}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 5 + slot},
                }).encode())

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        worker = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        self.args = ["--base-url", f"http://127.0.0.1:{server.server_port}/v1/",
                     "--model", "example", "--repeats", "2", "--max-tokens", "64"]

    def test_synchronized_batches(self):
        with redirect_stdout(io.StringIO()) as out:
            bench.main(self.args)
        self.assertNotIn("private", out.getvalue())
        report = json.loads(out.getvalue())
        self.assertEqual(len(self.calls), 15)
        self.assertEqual(len({body["messages"][0]["content"] for _, body in self.calls}), 15)
        for path, body in self.calls:
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(body["model"], "example")
            self.assertEqual(body["max_tokens"], 64)
            self.assertEqual(body["temperature"], 0)
            self.assertIs(body["stream"], False)
        self.assertEqual([row["concurrency"] for row in report["results"]], [1, 2, 4])
        for row, expected in zip(report["results"], (5, 11, 26)):
            self.assertEqual(len(row["runs"]), 2)
            rates = []
            for run in row["runs"]:
                self.assertEqual(len(run["requests"]), row["concurrency"])
                self.assertEqual(run["completion_tokens"], expected)
                for request in run["requests"]:
                    self.assertLessEqual(request["latency_s"], run["wall_s"])
                rates.append(expected / run["wall_s"])
                self.assertAlmostEqual(run["aggregate_tok_s"], rates[-1])
            self.assertAlmostEqual(row["median_aggregate_tok_s"], statistics.median(rates))

    def test_http_failure_does_not_emit_results(self):
        self.status = 503
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as failure:
                bench.main(self.args)
        self.assertEqual(failure.exception.code, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("HTTP 503", err.getvalue())

    def test_rejects_bad_usage(self):
        for count in (None, True, 0, -1, 1.5, "123"):
            with self.subTest(count=count), self.assertRaises(ValueError):
                bench.parse_usage(json.dumps({
                    "choices": [{"finish_reason": "length"}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": count},
                }))
        for raw in (b"not JSON", b"{}"):
            with self.assertRaises(ValueError):
                bench.parse_usage(raw)


if __name__ == "__main__":
    unittest.main()
