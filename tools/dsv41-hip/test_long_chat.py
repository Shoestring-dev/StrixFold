#!/usr/bin/env python3
"""long_chat.py against a stand-in server on localhost.

    python3 -m unittest tools/dsv41-hip/test_long_chat.py
"""
import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import long_chat  # noqa: E402

CORPUS = "".join(f"const line_{i} = {i};\n" for i in range(80000))


class Server(BaseHTTPRequestHandler):
    """Tokens are characters. A new part right after a recall is answered with the recall's key when the earlier turns'
    thinking is not in the prompt, issue #134's failure."""
    chats = []
    fail_at = None
    keeps = ("keep", "tools")  # the settings this server knows

    def log_message(self, *_):
        pass

    def send(self, value, status=200):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send({"data": [{"id": "stand-in"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = body["messages"]
        kept = "tools" in Server.keeps and any(m.get("tools") for m in messages) or \
            "keep" in Server.keeps and body.get("chat_template_kwargs") == {"drop_thinking": False}
        size = sum(len(m["content"]) + len(m.get("reasoning_content", "") if kept else "") for m in messages)
        if self.path == "/tokenize":
            return self.send({"count": size})
        if Server.fail_at is not None and len(Server.chats) >= Server.fail_at:
            return self.send({"error": "down"}, 503)
        Server.chats.append(messages)
        keys = dict(re.findall(r"Part (\d+) \(key=(K\d+)\)", "".join(m["content"] for m in messages)))
        asked = [re.match(r"What is the key of part (\d+)", m["content"]) for m in messages if m["role"] == "user"]
        if asked[-1]:
            answer = keys[asked[-1][1]]
        elif len(asked) > 5 and asked[-2] and not kept:
            answer = keys[asked[-2][1]]
        else:
            answer = "ok " + re.search(r"key=(K\d+)", messages[-1]["content"])[1]
        message = {"content": answer, "reasoning_content": "Some thought."}
        self.send({"choices": [{"message": message, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": size, "completion_tokens": 9}, "tensorfold": {"drafts": True}})


class LongChat(unittest.TestCase):
    def setUp(self):
        Server.chats, Server.fail_at, Server.keeps = [], None, ("keep", "tools")
        server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        patch = mock.patch.object(long_chat, "filler", lambda repo, rev: CORPUS)
        patch.start()
        self.addCleanup(patch.stop)

    def run_tool(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            long_chat.main([str(a) for a in argv])
        return out.getvalue()

    def run_chat(self, name, *argv):
        path = self.dir / name
        self.run_tool("run", self.base, path, "--seeds", 7, "--turns", 12, *argv)
        settings, records, _ = long_chat.load(path)
        return path, settings, records

    def wrong(self, records):
        return {turn: r["verdict"] for (_, turn), r in records.items() if r["verdict"] != "ok"}

    def test_dropped_thinking_fails_after_a_recall_and_kept_does_not(self):
        path, _, drop = self.run_chat("drop.jsonl", "--label", "base")
        kept, _, keep = self.run_chat("keep.jsonl", "--history", "keep", "--label", "kept")
        self.assertFalse(any(m.get("tools") for chat in Server.chats for m in chat))
        _, _, marked = self.run_chat("tools.jsonl", "--history", "tools")
        self.assertEqual(self.wrong(drop), {6: "stale", 11: "stale"})
        self.assertEqual(self.wrong(keep), {})
        self.assertEqual(self.wrong(marked), {})
        self.assertEqual({m["reasoning_content"] for chat in Server.chats for m in chat[1::2]}, {"Some thought."})
        text = self.run_tool("compare", path, kept)
        self.assertRegex(text, r"base +drop +high +2/12 +2 +0 +0 ")
        self.assertRegex(text, r"kept +keep +high +0/12 ")
        self.assertIn("only in the first: 7:6 7:11\n", text)
        self.assertIn("history: drop -> keep", text)

    def test_a_stopped_run_goes_on_where_it_ended(self):
        whole = self.run_chat("whole.jsonl")[2]
        Server.chats, Server.fail_at = [], 7
        with self.assertRaises(SystemExit):
            self.run_chat("cut.jsonl")
        with open(self.dir / "cut.jsonl", "ab") as f:
            f.write(b'{"seed": 7, "turn": 8, "con')
        Server.fail_at = None
        again = self.run_chat("cut.jsonl")[2]
        self.assertEqual(len(Server.chats), 12)
        drop = lambda recs: {k: {**r, "seconds": 0} for k, r in recs.items()}  # noqa: E731
        self.assertEqual(drop(again), drop(whole))
        with self.assertRaisesRegex(SystemExit, "other settings \\(effort\\)"):
            self.run_chat("cut.jsonl", "--effort", "low")

    def test_from_gives_a_second_server_the_first_ones_history(self):
        base, _, first = self.run_chat("base.jsonl")
        Server.chats = []
        _, _, some = self.run_chat("some.jsonl", "--from", base, "--only", "7:6", "7:12")
        self.assertEqual(sorted(some), [(7, 6), (7, 12)])
        self.assertEqual(len(Server.chats), 2)
        for k in some:
            self.assertEqual(some[k]["history_sha"], first[k]["history_sha"])
        # turn 6's wrong reply is in turn 12's history as the first run gave it
        self.assertEqual(Server.chats[1][11]["content"], first[(7, 6)]["content"])

    def test_a_server_that_does_not_keep_the_thinking_is_refused(self):
        Server.keeps = ("tools",)  # main at e7495f52: the switch is not read
        with self.assertRaisesRegex(SystemExit, "--history keep: .* does not keep the earlier thinking"):
            self.run_chat("keep.jsonl", "--history", "keep")
        self.assertEqual(len(self.run_chat("tools.jsonl", "--history", "tools")[2]), 12)

    def test_the_servers_settings_are_a_named_list_without_names_addresses_and_keys(self):
        conf = self.dir / "resolved.json"
        conf.write_text(json.dumps({
            "host": "my-box", "deploy": {"dir": "/home/me/x", "commit": "c0" * 20}, "config_sha256": "a1" * 32,
            "argv": ["/home/me/bin", "serve", "/home/me/model", "--host", "fd00::7", "--name", "my-model", "--api-key",
                     "sk-secret1", "--api-key=sk-secret2", "--master", "fe80::1", "--master-host", "node0.example.com",
                     "--parallel", "4", "--context", "node1.example.com", "--loop-guard"],
            "env": {"TF_DS_REPLAY_FLOOR": "1", "TF_DS_BUNDLE": "b2" * 32, "TF_COLL_KIND": "proxy",
                    "TF_DS_KIT": "/home/me/kit", "TF_DS_EDIT": "/home/me/edit", "TF_TP_MASTER": "fd00::2",
                    "TF_TP_STRIPE": "10.0.0.1", "TF_LINK": "my-box",
                    "TF_DS_POOL": "10.0.0.2", "TF_DS_AUX": "sk-secret3", "TF_DS_STREAMS": "fd00::3",
                    "TENSORFOLD_API_KEY": "sk-secret4", "TF_NEW": "sk-secret5"}}))
        path, settings, _ = self.run_chat("conf.jsonl", "--conf", conf, "--model", "my-model")
        self.assertEqual(settings["server"], {
            "commit": "c0" * 20, "config_sha256": "a1" * 32, "kit_manifest_sha256": None,
            "flags": "--parallel 4 --context set --loop-guard", "TF_DS_BUNDLE": "b2" * 32, "TF_DS_EDIT": "set",
            "TF_DS_POOL": "set", "TF_DS_STREAMS": "set", "TF_DS_REPLAY_FLOOR": "1", "TF_DS_AUX": "set",
            "TF_COLL_KIND": "proxy"})
        self.assertNotRegex(path.read_text(), r"secret|/home|my-|example|10\.0|fd00|fe80|TF_NEW|TF_LINK")

    def test_the_recorded_names_are_ones_the_server_is_started_with(self):
        text = (HERE / "serve_lib.sh").read_text()
        self.assertEqual([k for k in [*long_chat.ENV, *long_chat.VALUED, *long_chat.BARE] if k not in text], [])


class Conversation(unittest.TestCase):
    def test_the_conversations_are_the_issues(self):
        corpus = "x" * 7000000
        chat = long_chat.conversation(7, corpus, 39)
        self.assertEqual([int(re.search(r"part (\d+)", text)[1]) for text, _, recall in chat if recall],
                         [1, 1, 7, 14, 8, 19, 2])
        want = {turn: key for turn, (_, key, _) in enumerate(chat, 1)}
        self.assertEqual({t: want[t] for t in (16, 17, 25, 26, 36)}, {
            16: "K538485", 17: "K173248", 25: "K483452", 26: "K761259", 36: "K683705"})


if __name__ == "__main__":
    unittest.main()
