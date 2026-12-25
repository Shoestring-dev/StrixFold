"""A stand-in for the engine's server, for the tests of calibrate.py: no weights, known round costs."""
import http.server
import json
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calib import live, policy  # noqa: E402

RUNS = policy.sample()


class FakeServer(http.server.ThreadingHTTPServer):
    """An OpenAI-style server: shared rounds by the allocator's rule on a known curve, logged as rank 0 does."""
    daemon_threads = True

    def __init__(self, log, scale=0.35, others=0, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.log, self.scale, self.others, self.live, self.lock, self.asked = log, scale, others, {}, threading.Condition(), []
        self.stop, self.rng, self.most = False, random.Random(5), 4
        threading.Thread(target=self.serve_forever, daemon=True).start()
        threading.Thread(target=self.rounds, daemon=True).start()

    def rounds(self):
        while not self.stop:
            with self.lock:
                now = list(self.live.values())
            if not now:
                time.sleep(0.002)
                continue
            got = policy.allocate([x["run"][x["at"] % (len(x["run"]) - 1)][0] for x in now], live.explore(16), 8.0, 16)
            time.sleep((27.6 + 5.4 * (len(now) + sum(got))) * self.scale / 1000)
            with open(self.log, "a") as f:
                f.write("".join('{"verify": %d, "rows": %d, "ids": { 1, 2 }, "drawn": { 2, 3 }}\n' % (100 + x["at"], 1 + g) for x, g in zip(now, got)))
            with self.lock:
                for x, g in zip(now, got):
                    x["at"] += 1 + min(g, x["run"][x["at"] % (len(x["run"]) - 1)][1])
                    x["ready"].set()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        s = self.server
        self.reply(json.dumps({"status": "ok", "model": "m", "max_batch_size": s.most, "context_length": 9, "live": {"connections": len(s.live) + s.others, "waiting": 0}}).encode())

    def reply(self, b):
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        s, body = self.server, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s.asked.append(body)
        x = {"run": s.rng.choice(RUNS), "at": 0, "ready": threading.Event()}
        self.send_response(200)
        self.end_headers()
        with s.lock:
            s.live[id(x)] = x
        while x["at"] < body["max_tokens"]:
            x["ready"].wait(5)
            x["ready"].clear()
            self.wfile.write(b'data: {"choices": [{"delta": {"content": "secret words"}}]}\n\n')
            self.wfile.flush()
        with s.lock:
            del s.live[id(x)]
        self.wfile.write(b'data: {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": %d}, "speculative": {"rounds": 5, "drafted": 9, "accepted": 4}}\n\ndata: [DONE]\n\n' % x["at"])
