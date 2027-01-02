"""calibrate.py on made-up servers and a fake one: known curves come back, and bad measurements give no table."""
import contextlib
import copy
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calibrate  # noqa: E402
from calib import conf, fit, judge, live, policy, probe, synthetic, trace  # noqa: E402
from fake_server import FakeServer  # noqa: E402

RUNS = policy.sample()
STOCK = [36.06, 43.76, 50.38, 56.29, 59.52, 61.52, 66.27, 71.02, 75.77, 80.52, 85.27, 90.02, 94.77, 99.52, 104.27, 109.02]
FITTED = [27.6 + 5.4 * m for m in range(1, 17)]   # what the made-up "pair over USB4 TCP" costs
CONF = """WORLD=2
RANK0_HOST=node0                 # ssh name
ROUND_ROWS=16
STREAMS=4
PARALLEL=4
CONTEXT=65536
DRAFTS=1
WRAP0=                           # a command
WRAP1=
ROUND_MS=36.06,43.76,50.38,56.29,59.52,61.52,66.27,71.02,75.77,80.52,85.27,90.02,94.77,99.52,104.27,109.02
DRAFT_MS=0                       # inside
SERVE_PORT=18080
SERVE_NAME=dsv41
RUN_ROOT='$HOME/tfp/run/serve'
PROMPT_DISK_GIB=256
PEAK_GIB=101
"""


def kinds(r, kind="stop"):
    return [t for k, t in r["findings"] if k == kind]


def text(path):
    with open(path) as f:
        return f.read()


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = calibrate.main(list(args))
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


class Recovery(unittest.TestCase):
    """A known curve comes back, up to one constant (the engine learns the rest)."""

    def shape(self, kind, tol, **how):
        doc = synthetic.document(kind, RUNS, **how)
        r = judge.judge(doc, draws=40)
        self.assertEqual(kinds(r), [], kind)
        rows, want = r["measured_widths"], synthetic.truth(kind, 1)
        mid = fit.median([r["table"][m - 1] - want[m - 1] for m in rows])
        for m in rows:
            self.assertLess(abs(r["table"][m - 1] - want[m - 1] - mid), tol * want[m - 1], f"{kind}: {m} rows")
        return r

    def test_lines(self):
        for kind in ("pair over USB4 TCP", "pair over RDMA", "slow link"):
            with self.subTest(kind):
                self.shape(kind, 0.03, seed=3)

    def test_curves_that_are_not_lines(self):
        for kind in ("a step at 9 rows", "flattening", "GB10 reference"):
            with self.subTest(kind):
                self.shape(kind, 0.06, seed=4, starts=(None, None))

    def test_wide_rounds(self):
        r = self.shape("four boxes, 48 rows", 0.05, streams=8, seed=5)
        self.assertEqual(len(r["table"]), 48)

    def test_a_late_part_goes_back_to_its_round(self):
        """1 ms a row shows up one round later; the row cost still holds all of it."""
        r = self.shape("pair over USB4 TCP", 0.03, seed=6, tail=1.0)
        self.assertAlmostEqual(r["row_ms"], 5.4, delta=0.25)

    def test_the_offsets_are_what_the_engine_learns(self):
        r = judge.judge(synthetic.document("pair over USB4 TCP", RUNS, seed=8, noise=0.01, stall=0, start_sd=0), draws=20)
        self.assertEqual(min(r["overhead"].values()), 0)
        for n, x in ((2, 4.7), (3, 7.4), (4, 7.8)):
            self.assertAlmostEqual(r["overhead"][f"{n}, short"], x, delta=1.0)

    def test_the_range_holds_the_truth_about_as_often_as_it_says(self):
        """Of sixty one-start calibrations, at least 51 (85 %) hold the true 5.40 ms in their 90 % range."""
        hit = 0
        for i in range(60):
            r = judge.judge(synthetic.document("pair over USB4 TCP", RUNS, seed=100 + i, rounds=100), draws=60)
            hit += r["row_ms_90"][0] <= 5.4 <= r["row_ms_90"][1]
        self.assertGreaterEqual(hit, 51)

    def test_forced_starts_agree(self):
        r = judge.judge(synthetic.document("pair over USB4 TCP", RUNS, seed=9, starts=(None, 2, None, 5, None)), draws=20)
        self.assertEqual([t for t in kinds(r, "warn") if "forced" in t], [])


class Doubt(unittest.TestCase):
    """Measurements that should not become a table, or not without a word."""

    def setUp(self):
        self.doc = synthetic.document("pair over USB4 TCP", RUNS, seed=2)

    def judge(self, doc=None):
        return judge.judge(doc or self.doc, draws=20)

    def test_only_a_try_prints_lines_for_serve_conf(self):
        r = {**self.judge(), "verdict": "try"}
        self.assertRegex(calibrate.snippet(r, self.doc), r"\nROUND_MS=[\d.,]+\n$")
        for v in ("keep", "measured", "unreliable"):
            self.assertIsNone(calibrate.snippet({**r, "verdict": v}, self.doc))
        self.assertIsNone(calibrate.snippet(r, {**self.doc, "complete": False}))

    def refused(self, r, word):
        self.assertEqual(r["verdict"], "unreliable")
        self.assertTrue(any(word in t for t in kinds(r)), kinds(r))
        self.assertIsNone(calibrate.snippet(r, self.doc))
        self.assertIsNone(r["table"])
        self.assertNotIn("fitted  ", calibrate.report(r, self.doc))

    def test_too_few_rounds(self):
        self.refused(self.judge(synthetic.document("pair over USB4 TCP", RUNS, rounds=12)), "too few")

    def test_one_width_only(self):
        self.refused(self.judge(synthetic.document("pair over USB4 TCP", RUNS, starts=(3,))), "too few rounds of different widths")

    def test_nothing_at_all(self):
        self.doc["starts"][0]["trace"] = []
        self.refused(self.judge(), "too few")

    def test_someone_else_on_the_server(self):
        t = self.doc["starts"][0]["trace"]
        g = self.doc["starts"][0]["groups"][0]
        for x in [x for x in t if g["t0"] < x[0] < g["t1"]][20:40]:
            t.append([x[0] + 0.3, 9000, 2])
        t.sort()
        self.refused(self.judge(), "someone else")

    def test_a_connection_that_is_not_the_tools(self):
        self.doc["starts"][0]["strangers"] = 1
        self.refused(self.judge(), "more connections")

    def test_stalls(self):
        self.refused(self.judge(synthetic.document("pair over USB4 TCP", RUNS, stall=0.12)), "stalled")

    def test_noise(self):
        self.refused(self.judge(synthetic.document("pair over USB4 TCP", RUNS, noise=0.25)), "noise")

    def test_drift(self):
        self.refused(self.judge(synthetic.document("pair over USB4 TCP", RUNS, drift=0.3)), "drift")

    def test_a_slow_start_is_named(self):
        doc = synthetic.document("pair over USB4 TCP", RUNS, starts=(None, None, None))
        rows, curve = synthetic.CURVES["pair over USB4 TCP"]
        doc["starts"][1] = synthetic.start("s2", curve, rows, RUNS, 77, scale=1.12)
        r = self.judge(doc)
        self.assertEqual(r["verdict"], "unreliable")
        self.assertTrue(any(t.startswith("s2:") for t in kinds(r)), kinds(r))

    def test_heat_and_falling_clocks_are_said(self):
        self.doc["starts"][0]["sensors"] = [[0, 2000 * i, 120.0, 96.0 if i > 30 else 80.0, 2900.0 if i < 20 else 2300.0] for i in range(60)]
        w = " ".join(kinds(self.judge(), "warn"))
        self.assertIn("96 C", w)
        self.assertIn("clock fell", w)

    def test_a_failed_request_costs_its_group_only(self):
        self.doc["starts"][0]["groups"][0]["requests"] = [{"error": "x"}]
        r = self.judge()
        self.assertTrue(any("request failed" in t for t in kinds(r, "warn")))
        self.assertIsNotNone(r["table"])

    def test_lost_log_lines(self):
        s = self.doc["starts"][0]
        s["trace"] = [x for i, x in enumerate(s["trace"]) if i % 9]
        self.assertTrue(any("do not follow" in t for t in kinds(self.judge(), "warn")))

    def test_widths_that_change_along_a_reply_are_no_drift(self):
        """Narrow rounds first, wide ones later, a late part of 2 ms a row, and a constant speed."""
        t, tr, was = 1000.0, [], 2
        rng = random.Random(4)
        for k in range(200):
            m = rng.choice((2, 3, 4) if k < 100 else (4, 5, 6))
            t, was = t + 27 + 3.4 * m + 2 * was + rng.gauss(0, 0.5), m
            tr.append([t, 100 + k * 7, m])
        for a, b in zip(tr, tr[1:]):
            b[1] = a[1] + 1
        cs, say = judge.cells({"starts": [{"id": "s1", "trace": tr, "groups": [{"name": "g", "streams": 1, "context": "short", "requests": [{}], "t0": 0, "t1": t + 1}]}]})
        self.assertLess(abs(cs[0]["drift"]), 0.01)
        self.assertAlmostEqual(cs[0]["row"], 5.4, delta=0.1)
        self.assertEqual(say, [])

    def test_starts_that_measured_different_things(self):
        doc = synthetic.document("pair over USB4 TCP", RUNS, starts=(None,) * 4)
        for i, s in enumerate(doc["starts"]):
            s["groups"] = [g for g in s["groups"] if g["streams"] == i + 1]
        self.assertIsNotNone(self.judge(doc)["row_ms_90"])

    def test_wide_rounds_never_seen(self):
        s = self.doc["starts"][0]
        s["groups"] = [g for g in s["groups"] if g["streams"] == 1]
        self.refused(self.judge(), "only an extension")

    def test_a_step_that_hides_between_stream_counts(self):
        """One stream sees 2-5 rows, two see 7-12: a jump at 6 rows would pass for the second stream's extra."""
        rng, t, tr, gs = random.Random(3), 1000.0, [], []
        for n, widths in ((1, range(2, 6)), (2, range(7, 13))):
            t0, at = t, [100 * (i + 1) for i in range(n)]
            for _ in range(200):
                m = rng.choice(widths)
                t += 27 + 5 * m + (20 if m > 5 else 0) + rng.gauss(0, 0.5)
                for i, r in enumerate([m] if n == 1 else [m // 2, m - m // 2]):
                    tr.append([t + 0.2 * i, at[i], r])
                    at[i] += 1
            gs.append({"name": f"g{n}", "streams": n, "context": "short", "requests": [{}] * n, "t0": t0, "t1": t + 1})
            t += 500
        doc = {**self.doc, "server": {**self.doc["server"], "streams": 2}, "starts": [{"id": "s1", "forced": None, "groups": gs, "trace": tr}]}
        self.refused(self.judge(doc), "too few widths")

    def test_a_group_of_two_widths_that_touches_no_other(self):
        doc = copy.deepcopy(self.doc)
        s = doc["starts"][0]
        s["groups"] = [g for g in s["groups"] if g["streams"] == 1]
        t, at = s["trace"][-1][0] + 1000, [50, 5000, 9000]
        s["groups"].append({"name": "g3", "streams": 3, "context": "short", "requests": [{}] * 3, "t0": t, "t1": t + 1e6})
        for k in range(100):
            t += 120
            for i, r in enumerate((4, 4, 5 + k % 2)):
                s["trace"].append([t + 0.2 * i, at[i], r])
                at[i] += 1
        self.refused(self.judge(doc), "too few widths")

    def test_time_that_was_not_measured_is_said(self):
        for share in ({1: 0.01, 5: 0.99}, {1: 0.9, 5: 0.1}):
            self.refused(judge.judge(self.doc, share, RUNS, draws=20), "were not measured")
        self.assertFalse(any("were not measured" in t for _, t in judge.judge(self.doc, calibrate.SHARE, RUNS, draws=20)["findings"]))

    def test_mixed_configurations(self):
        doc = synthetic.document("pair over USB4 TCP", RUNS, starts=(None, None))
        doc["starts"][0]["conf"], doc["starts"][1]["conf"] = "a", "b"
        self.assertTrue(any("same configuration" in t for t in kinds(self.judge(doc))))

    def test_rounds_that_cannot_be_are_refused(self):
        self.doc["starts"][0]["trace"][5][2] = 17
        with self.assertRaises(conf.Refused):
            self.judge()

    def test_a_round_after_an_impossible_one_is_left_out(self):
        """Two log lines read late as one: what follows such a round says nothing of the lag."""
        walls = judge.trace.walls
        with unittest.mock.patch.object(judge.trace, "walls", lambda *x: ([(a, b, c, 20 if i % 9 == 4 else d) for i, (a, b, c, d) in enumerate(walls(*x)[0])], walls(*x)[1])):
            cs, _ = judge.cells(self.doc)
        self.assertTrue(cs and all(p <= 16 for c in cs for _, _, p, _ in c["raw"]))

    def test_each_set_of_texts_has_its_own_questions(self):
        self.assertEqual((len(probe.TASKS), len(set(probe.TASKS))), (24, 24))
        self.assertNotEqual(probe.filler(2000, 1), probe.filler(2000, 2))

    def test_a_run_that_stopped_early_says_so(self):
        self.doc["complete"] = False
        self.assertTrue(any("did not come to its end" in t for t in kinds(self.judge())))

    def test_one_start_says_what_it_cannot_know(self):
        self.assertTrue(any("one server start" in t for t in kinds(self.judge(), "note")))


class Engine(unittest.TestCase):
    """policy.py is the engine's rule."""

    def test_allocate_as_the_zig_tests_and_by_hand(self):
        self.assertEqual(policy.allocate([[0.9, 0.5], [0.8]], [30 + 5 * i for i in range(16)], 0, 16), [2, 1])
        self.assertEqual(policy.allocate([[0.1]], [10, 20], 0, 16), [0])
        self.assertEqual(policy.allocate([[0.5], [0.5]], [1, 1, 1.0], 0, 3), [1, 0])      # a tie goes to the first stream, 16 rows are never passed
        self.assertEqual(policy.allocate([[0.2, 0.2, 0.2, 0.2]], [1.0], 0, 16), [4])       # past the table's end a row is free

    def test_the_best_cut_is_found_past_a_dip(self):
        self.assertEqual(policy.allocate([[0.9, 0.9, 0.9]], [10, 20, 20.1, 20.2], 0, 16), [3])

    def test_a_table_off_by_a_constant_does_the_same_unless_it_is_too_high(self):
        wall = synthetic.truth("pair over USB4 TCP", 4)
        exact, low, high = (policy.speed(RUNS, 4, [x - d for x in wall], wall, 16) for d in (0, 8, -25))
        self.assertLess(abs(low / exact - 1), 0.006)
        self.assertGreater(abs(high / exact - 1), 0.0005)

    def test_the_walls_do_not_depend_on_the_table(self):
        by, all_ = policy.gain(RUNS, STOCK, STOCK, {1: synthetic.truth("pair over USB4 TCP", 1)}, 16)
        self.assertEqual((by, all_), ({1: 0.0}, 0.0))


class Trace(unittest.TestCase):
    def test_the_three_ways_a_line_carries_its_time(self):
        v = '{"verify": 18, "rows": 2, "ids": { 294, 8760 }, "drawn": { 8760, 344 }}'
        t, bare = trace.parse([f"2026-01-02T05:04:05.664125+02:00 box server[1]: {v}", f"2026-01-02T05:04:05.664125+0200 box x: {v}", f"2026-01-02T03:04:05.664125Z {v}", f"1767323045664.125 {v}", v, "noise", "x " + v])
        self.assertEqual({round(x[0], 1) for x in t}, {1767323045664.1})
        self.assertEqual((len(t), bare, t[0][1:]), (4, 2, (18, 2)))

    def test_rounds_are_told_apart_and_chained(self):
        t = [(0, 10, 3), (0.4, 50, 2), (60, 12, 3), (60.3, 51, 2), (130, 13, 1), (130.2, 53, 1), (200, 99, 1), (200.2, 54, 1)]
        w, seen = trace.walls(t, 2)
        self.assertEqual([(x[1], round(x[2], 1), x[3]) for x in w], [(5, 60, 5), (2, 70, 5)])
        self.assertEqual(seen["unchained"], 2)


class Conf(unittest.TestCase):
    def test_read_takes_the_last_plain_value(self):
        c = conf.read(CONF + "STREAMS=2\nEMPTY=      # nothing\n#STREAMS=9\n")
        self.assertEqual((c["STREAMS"], c["RANK0_HOST"], c["WRAP0"], c["EMPTY"], c["RUN_ROOT"]), ("2", "node0", "", "", "$HOME/tfp/run/serve"))
        self.assertEqual(conf.current(c), (STOCK, 0.0))

    def test_the_repositorys_own_conf(self):
        with open(os.path.join(HERE, "..", "dsv41-hip", "serve.conf")) as f:
            c = conf.read(f.read())
        self.assertGreaterEqual(len(conf.current(c)[0]), conf.number(c, "ROUND_ROWS", 16))
        self.assertEqual(c["RANK0_HOST"], "node0")

    def test_bad_tables_are_refused_as_the_engine_does(self):
        for bad in ("", ",", "1,", "1,,2", "nan", "inf", "0", "-1", "2,-3", "1e999", ",".join(["1"] * 49)):
            with self.assertRaises(conf.Refused, msg=bad):
                conf.prices(bad)
        with self.assertRaises(conf.Refused):
            conf.dump([3.0, 2.0])

    @unittest.skipUnless(shutil.which("bash"), "no bash")
    def test_the_shell_reads_a_test_copy_as_meant(self):
        said = {r: {"env": "/usr/bin/env", "timeout": "/usr/bin/timeout"} for r in (0, 1)}
        copy_ = conf.derived(CONF, live.changes(conf.read(CONF), 3, 18090, "tfp/run/calibrate/x", 900, live.explore(16), ("x-r0", "x-r1"), said))
        self.assertTrue(copy_.startswith(CONF.rstrip("\n")))
        out = subprocess.run(["bash", "-c", 'source /dev/stdin; echo "$SERVE_HOST|$SERVE_PORT|$RUN_ROOT|$FIX_K|$PROMPT_DISK_GIB|$WRAP0|$BENCH|$STREAMS|${ROUND_MS%%,*}|$FROZEN_TIMING"'], input=copy_, capture_output=True, text=True).stdout.strip()
        self.assertEqual(out, "127.0.0.1|18090|$HOME/tfp/run/calibrate/x/run|3|0|/usr/bin/env STRIXFOLD_CALIBRATE=x-r0 /usr/bin/timeout -s TERM -k 90 900|0|4|30.00|1")


class Private(unittest.TestCase):
    def test_nothing_that_ships_holds_token_ids(self):
        here = os.path.dirname(os.path.abspath(__file__))
        for top, _, files in os.walk(here):
            for f in files:
                p = os.path.join(top, f)
                if f.startswith("test_") or f == "fake_server.py" or f.endswith(".pyc"):   # made-up ids
                    continue
                with open(p, "rb") as g:
                    self.assertNotRegex(g.read(), rb'"(ids|drawn|text|content)": *[\[{] *-?[0-9]', p)

    def test_each_free_start_has_its_own_texts_and_a_forced_one_repeats_one(self):
        a = calibrate.argparse.Namespace(mode="full", streams=None, contexts="short", seed=1, port=18090)
        starts = calibrate.plan(a, conf.read(CONF))["starts"]
        texts = [{(g["name"], g["seed"], g["task"], g["texts"], g["tokens"]) for g in s["groups"]} for s in starts]
        free = [t for t, s in zip(texts, starts) if s["forced"] is None]
        self.assertEqual(len({x[1] for t in free for x in t}), sum(map(len, free)))
        for t, s in zip(texts, starts):
            if s["forced"] is not None:
                self.assertEqual(sum(t <= f for f in free), 1)

    def test_only_numbers_of_a_reply_are_kept(self):
        self.assertEqual([probe.count(x) for x in (7, 0, "secret", 1.5, True, None, ["x"])], [7, 0, None, None, None, None, None])
        self.assertIsNone(probe.count(-1))


class Tool(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        self.conf = self.write("serve.conf", CONF)
        self.saved = self.write("m.json", json.dumps(synthetic.document("pair over USB4 TCP", RUNS, table=STOCK, seed=2)))

    def write(self, name, text):
        p = os.path.join(self.d, name)
        with open(p, "w") as f:
            f.write(text)
        return p

    def test_without_run_it_only_plans(self):
        real, live.subprocess = live.subprocess, None  # any command would fail
        try:
            rc, out, err = run("--full", "--conf", self.conf, "--contexts", "short,12000")
        finally:
            live.subprocess = real
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("5 server starts", out)
        self.assertRegex(out, r"about \d+ minutes")
        self.assertIn("Add --run", out)

    def test_orders_are_shuffled_and_repeatable(self):
        a = calibrate.argparse.Namespace(mode="full", streams=None, contexts="short", seed=1, port=18090)
        c = conf.read(CONF)
        p, q = calibrate.plan(a, c), calibrate.plan(a, c)
        self.assertEqual(p, q)
        a.seed = 2
        self.assertNotEqual([s["groups"] for s in p["starts"]], [s["groups"] for s in calibrate.plan(a, c)["starts"]])

    def test_offline_prints_a_table_that_the_engine_accepts(self):
        rc, out, _ = run("--offline", self.saved)
        self.assertEqual(rc, 0)
        v = conf.prices(re.search(r"^ROUND_MS=(.*)$", out, re.M)[1])
        self.assertEqual(len(v), 16)
        self.assertTrue(calibrate.rising(v))
        self.assertNotIn("DRAFT_MS", out)
        rc, out, _ = run("--offline", self.saved, "--json")
        r = json.loads(out)
        self.assertEqual((rc, r["schema"], len(r["table"])), (0, "strixfold-calibration-result/1", 16))

    def test_offline_twice_is_the_same(self):
        self.assertEqual(run("--offline", self.saved), run("--offline", self.saved))

    def test_compare(self):
        rc, out, _ = run("--compare", self.conf, "--offline", self.saved)
        self.assertEqual(rc, 0)
        self.assertIn("compared", out)
        self.assertNotIn("For serve.conf", out)
        rc, out, _ = run("--compare", self.write("x.conf", CONF.replace("DRAFT_MS=0 ", "DRAFT_MS=3.5 ") + "ROUND_MS=30,35,34\nFIX_K=2\n"))
        self.assertEqual(rc, 0)
        for x in ("3 entries", "rows 4 to 16", "do not rise", "FIX_K=2", "very first drafts"):
            self.assertIn(x, out)

    def test_what_it_refuses(self):
        for args, word in ((("--offline", self.write("a.json", "{")), "not JSON"), (("--offline", self.write("b.json", '{"schema": "x"}')), "not a strixfold"),
                           (("--offline", self.write("c.json", '{"schema": "strixfold-calibration/1", "server": {"round_rows": 16}, "starts": []}')), "damaged"),
                           (("--conf", self.conf, "--contexts", "40000"), "does not fit"), (("--conf", self.write("d.conf", CONF + "DRAFTS=0\n")), "DRAFTS"),
                           (("--conf", self.write("e.conf", CONF + "WORLD=4\n")), "--attach"), (("--conf", os.path.join(self.d, "none")), "no file"),
                           (("--conf", self.write("f.conf", CONF + "WRAP0='/opt/rocprof --'\n")), "WRAP0"), (("--offline", self.saved, "--share", "x"), "--share"),
                           (("--conf", self.conf, "--contexts", "long"), "--contexts"), (("--conf", self.conf, "--contexts", "-5"), "does not fit"), (("--conf", self.conf, "--port", "80"), "--port"),
                           (("--attach", "http://127.0.0.1:1", "--log", "x"), "--conf"), (("--compare", self.conf, "--run"), "--compare"),
                           (("--conf", self.conf, "--attach", "http://127.0.0.1:1", "--out", os.path.join(self.d, "never")), "--log")):
            rc, out, err = run(*args)
            self.assertEqual(rc, 1, args)
            self.assertIn(word, err)

        self.assertFalse(os.path.exists(os.path.join(self.d, "never")))
        rc, out, _ = run("--compare", self.conf, "--json")
        self.assertEqual((rc, json.loads(out)["used"]), (0, STOCK))

    def test_an_unreliable_measurement_has_its_own_exit(self):
        p = self.write("n.json", json.dumps(synthetic.document("pair over USB4 TCP", RUNS, noise=0.3)))
        rc, out, _ = run("--offline", p)
        self.assertEqual(rc, 4)
        self.assertNotIn("ROUND_MS=", out)


class Measuring(unittest.TestCase):
    """--attach against the fake server: requests, log, clock and analysis together."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        self.log = os.path.join(self.d, "rank0.log")
        open(self.log, "w").close()
        self.conf = os.path.join(self.d, "serve.conf")
        with open(self.conf, "w") as f:
            f.write(CONF)

    def server(self, **how):
        s = FakeServer(self.log, **how)
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        self.addCleanup(setattr, s, "stop", True)
        return s

    def test_a_curve_through_the_whole_path(self):
        s, out = self.server(), os.path.join(self.d, "out")
        rc, _, err = run("--attach", f"http://127.0.0.1:{s.server_port}", "--log", self.log, "--conf", self.conf, "--out", out)
        with open(os.path.join(out, "measurements.json")) as f:
            saved = f.read()
        self.assertNotIn("secret", saved)
        self.assertNotIn('"ids"', saved)
        r = json.loads(text(os.path.join(out, "result.json")))
        self.assertIsNotNone(r["table"], err)
        self.assertAlmostEqual(r["row_ms"] / (5.4 * s.scale), 1, delta=0.12)
        self.assertEqual({len(b["messages"]) for b in s.asked}, {1})
        self.assertEqual(text(self.conf), CONF)

    def test_it_leaves_a_busy_server_alone(self):
        s = self.server(others=1)
        rc, _, err = run("--attach", f"http://127.0.0.1:{s.server_port}", "--log", self.log, "--conf", self.conf, "--out", os.path.join(self.d, "o"))
        self.assertEqual((rc, s.asked), (1, []))
        self.assertIn("someone else", err)

    def test_a_server_for_fewer_chats_is_refused(self):
        s = self.server()
        with open(self.conf, "a") as f:
            f.write("STREAMS=4\n")
        s.most = 1
        rc, _, err = run("--attach", f"http://127.0.0.1:{s.server_port}", "--log", self.log, "--conf", self.conf, "--out", os.path.join(self.d, "o"))
        self.assertEqual((rc, s.asked), (1, []))
        self.assertIn("--streams", err)

    def test_a_log_that_moves_by_itself_is_another_servers(self):
        s = self.server()
        s.log = os.devnull
        halt = threading.Event()

        def other():
            while not halt.wait(0.05):
                with open(self.log, "a") as f:
                    f.write('{"verify": 7, "rows": 2, "ids": { 1 }}\n')
        threading.Thread(target=other, daemon=True).start()
        self.addCleanup(halt.set)
        rc, _, err = run("--attach", f"http://127.0.0.1:{s.server_port}", "--log", self.log, "--conf", self.conf, "--out", os.path.join(self.d, "o"))
        self.assertEqual((rc, s.asked), (1, []))
        self.assertIn("another server's log", err)

    def test_a_log_without_rounds_is_said(self):
        s = self.server()
        s.log = os.devnull
        rc, _, err = run("--attach", f"http://127.0.0.1:{s.server_port}", "--log", self.log, "--conf", self.conf, "--out", os.path.join(self.d, "o"))
        self.assertEqual((rc, len(s.asked)), (1, 1))   # a server that is not the log's gets one short request
        self.assertIn("TRACE_ROUNDS=1", err)


class Projection(unittest.TestCase):
    """What the made-up drafts make of a measurement."""

    @classmethod
    def setUpClass(cls):
        cls.doc = synthetic.document("pair over USB4 TCP", RUNS, table=STOCK, seed=2)

    def judge(self, table=None, share=None, doc=None):
        return judge.judge(doc or self.doc, share or calibrate.SHARE, RUNS, table, draws=40)

    def test_the_drafts_look_like_a_drafters(self):
        places = [x for run in RUNS for x in run]
        for d, share in enumerate((0.84, 0.63, 0.45, 0.32, 0.24)):
            self.assertAlmostEqual(sum(c[d] for c, _ in places) / len(places), share, delta=0.03)
            self.assertAlmostEqual(sum(n > d for _, n in places) / len(places), share, delta=0.03)
        self.assertTrue(all(b <= a for c, _ in places for a, b in zip(c, c[1:])))

    def test_free_and_forced_starts_give_the_same_table(self):
        free, forced = (judge.judge(synthetic.document("pair over USB4 TCP", RUNS, seed=11, starts=s), draws=40) for s in ((None,), (1, 2, 3, 4, 5)))
        self.assertAlmostEqual(free["row_ms"], forced["row_ms"], delta=0.3)

    def test_a_poor_table_is_changed_and_a_fitted_one_kept(self):
        for table, verdict in ((conf.full(conf.SPARK, 16), "try"), (FITTED, "keep")):
            r = self.judge(table)
            lo, hi = r["projected_gain_90"]
            self.assertEqual(r["verdict"], verdict)
            self.assertTrue(lo - 0.15 <= r["projected_gain_pct"]["all"] <= hi + 0.15, (lo, r["projected_gain_pct"], hi))

    def test_shares_count_only_what_they_name(self):
        one_chat = self.judge(share={1: 1.0})["projected_gain_pct"]
        self.assertEqual(one_chat["all"], one_chat["1"])
        with self.assertRaises(conf.Refused):
            self.judge(share={7: 1.0})

    def test_time_without_drafts_gains_nothing(self):
        doc = copy.deepcopy(self.doc)
        whole = self.judge(share={1: 0.5, 2: 0.5}, doc=doc)["projected_gain_pct"]
        doc["server"]["settings"] = {"DRAFT_BYPASS_AT": "2"}
        half = self.judge(share={1: 0.5, 2: 0.5}, doc=doc)["projected_gain_pct"]
        self.assertAlmostEqual(half["all"], whole["1"] / 2, delta=0.03)

    def test_the_report_tells_measured_from_unmeasured_rows(self):
        doc = synthetic.document("four boxes, 48 rows", RUNS, streams=8, seed=5)
        r = judge.judge(doc, draws=20)
        r["measured_widths"] = [m for m in r["measured_widths"] if m not in (10, 11)]
        for g in r["groups"]:
            g["widths"] = {m: v for m, v in g["widths"].items() if m in r["measured_widths"]}
        said = {int(x.split()[0]): x for x in calibrate.report(r, doc).splitlines() if re.match(r" +\d+ +\d+ +[\d.]+ +[\d.]+ +[\d.]+ - ", x)}
        self.assertEqual(len(said), 48)
        for m, x in said.items():
            want = None if m in r["measured_widths"] else "interpolated" if r["measured_widths"][0] < m < r["measured_widths"][-1] else "extrapolated"
            self.assertEqual(x.split()[-1] if x.split()[-1].endswith("polated") else None, want, x)
        self.assertIn("10 (interpolated), 11 (interpolated)", calibrate.snippet({**r, "verdict": "try"}, doc))


if __name__ == "__main__":
    unittest.main()
