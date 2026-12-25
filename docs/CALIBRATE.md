# Calibrating ROUND_MS

`./strixfold calibrate` measures what a decode round costs on your boxes and prints a `ROUND_MS` line for `serve.conf`. It is optional. It
changes nothing by itself, and a new table changes speed only: how many drafts a round checks, never which tokens are right.

## Why it matters

Each decode round verifies one row a stream plus one row a draft. More drafts can land more tokens, but every row makes the round longer.
The allocator (`win.allocate`, `zig/src/core/lanes/`) takes the drafts with the best chances, one by one, and keeps the cut with the most

    expected tokens / (ROUND_MS[rows] + overhead)

`overhead` is learned for each number of streams while the server runs. The shape of the table is not learned: it comes from `ROUND_MS`. If it
says a row is cheaper than it is, rounds carry drafts that do not pay; if it says dearer, good drafts are left out.

What a row costs depends on the GPU's memory bandwidth, the power limit, the checkpoint and the link between the boxes (USB4, a network card,
TCP or RDMA). The table in the repository was measured on one kind of pair, so yours may differ. A fast link does not promise a gain.

## Before you start

- A pair that already serves with `first_light.sh`, with drafts on (`DRAFTS=1`).
- Linux 5.3 and Python 3.9 or later on both boxes. No other packages.
- Run it on rank 1's box, where `first_light.sh` runs and `ssh RANK0_HOST` needs no password; on rank 0's box it refuses. With a container install, run it in the
  container's shell; `/var/tmp` must be shared with the host, since the GPU lock is there.
- **The pair to itself.** Stop your server first and start it again afterwards; the tool does neither. With an engine running or the GPU lock held on
  either box it refuses, also when the box reports a GPU over 20 % busy or more than 16 GiB of GPU memory in use.

| | Server starts | Time | Needs |
|---|---|---|---|
| `--quick` | 1 | about 5 minutes planned; 3.3 measured on a pair of MS-S1 MAX | the memory your server needs (`PEAK_GIB` + 8 GiB free a box) |
| `--full` | 5, two with forced draft counts | about 20 minutes planned; not yet run on real boxes | the same |
| `--offline` | none | seconds | a saved `measurements.json` |

## Use

```
./strixfold calibrate                                 # the plan and its time; starts nothing
./strixfold calibrate --quick --run                   # measure
./strixfold calibrate --full --run                    # also shows how much server starts differ
./strixfold calibrate --offline measurements.json     # analyse a saved measurement again
```

`--run` starts a test server on 127.0.0.1:18090 (`--port`) with a copy of your `serve.conf`, the same engine and model, sends it fixed prompts, reads
the round times from its log and takes it down, also after Ctrl-C. Results go to `~/strixfold-calibration/TIME/`:

| File | What |
|---|---|
| `report.txt`, `result.json` | the result, for people and for programs |
| `round_ms.conf` | the `ROUND_MS` line for `serve.conf`; only there when the result is TRY |
| `measurements.json` | every round's time and rows; no text and no tokens |

Each run also leaves a small folder with its logs in `~/tfp/run/calibrate/` on both boxes. `./strixfold calibrate --clean` removes those of runs that both
boxes confirmed as ended; your results stay. An interrupted run needs `--cleanup RUN` first.

More options: `--contexts short,12000` (long chats too), `--streams 2` (up to two chats at once), `--share 1:0.8,2:0.2` (how you use the pair; weights the table),
`--compare other.conf --offline FILE` (judge another table by a measurement), `--compare serve.conf` (look a table over without one).
For a server that `first_light.sh` does not run: start it yourself with `TRACE_ROUNDS=1` and use
`--attach URL --log RANK0_LOG --conf ITS_CONF`, with `--ssh BOX` when that log is on another box. The result is compared with the `ROUND_MS` in `ITS_CONF`, and the tool
cannot check that the server really runs with it. `TRACE_ROUNDS=1` writes token ids to the log, so do not leave it on.

## Reading the result

- **TRY**: the fitted table is projected at least 0.3 % faster, the 90 % range is above zero, and drafts that land more or less often do not turn that
  around. Test it against the old one.
- **KEEP**: not worth a restart, so no line for `serve.conf` is printed.
- **UNRELIABLE** (exit status 4, or 1 when the run did not finish): no table; the STOP lines say why. Lines marked warning do not stop a table; read them.

`rounds` in the report is how many rounds of that width were measured. `fitted` is one smooth curve through all of them, not a raw average. A row without
rounds is marked `interpolated` or `extrapolated`: its price is a guess from the curve.

The projection replays the engine's rule on made-up drafts with your round costs. It is not a speed test: how often your drafts land, and so what you gain,
may differ. The 90 % ranges cover the scatter of the rounds, and of the starts with `--full`; with one start the tool assumes that starts differ by about 1 %. They take
the made-up drafts, the prompts and one curve for all stream counts as given. In simulations where that curve was not quite right, the range missed the true row cost in
a quarter to two fifths of the runs. Only an A/B test of the two tables settles it.

## Applying it, and going back

1. Keep a copy of `serve.conf`. Put the `ROUND_MS` line of `round_ms.conf` in place of yours, **the same on both boxes**.
2. Restart the pair and compare your usual requests under both tables, more than one start each.
3. To go back, restore the copy on both boxes and restart. `round_ms.conf` also names the old values in a comment.

Leave `DRAFT_MS` as it is. The measured time runs from round to round, so the drafter's pass is already in the table, but the engine uses `DRAFT_MS` only where it
picks a chat's first draft depth; the shared rounds read `ROUND_MS`.

Calibrate again after a change of boxes, link or transport, checkpoint, power profile, or an engine update that changes decode speed.

## If something goes wrong

- *A server is running / the GPU lock is held*: stop your server on both boxes, then run it again.
- *It could not confirm that the test server is gone* (a broken link, say): a guard on each box ends the test by itself, starting 90 seconds after it last heard
  from the tool. Before you start your own server, run `./strixfold calibrate --cleanup RUN` (with the same `--conf`, if you gave one) until it says
  `gone` for both boxes.
- *UNRELIABLE, stalls, noise or drift*: something else used the boxes, or they were hot. Try again on idle boxes.
- *UNRELIABLE, rounds off the curve*, or *too few shared widths*: the cost has a step the curve cannot follow, or could hide one. The tool then gives no table.
- *A setting comes out differently on the two boxes*: write it as a plain `KEY=value` line in a copy and give that with `--conf`.

While a test server runs, its log holds the token ids of the fixed prompts and their replies, readable by your user only; they are taken out when it ends.

## Limits

- `--quick` was run on one pair (USB4). `--full`, and recovery from a really broken link, were only tested with stand-in engines and a stand-in `ssh`.
- The STOP and warning limits come from one pair, so an unusual but healthy pair may be refused.
- Not measured: copied drafts, images, chats that join in the middle, and more than eight streams.
- `--run` is for the two-box kit only.
