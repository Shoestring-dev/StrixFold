# The KL check: is a change that is not bit-exact still right?

Most changes to this port can be checked bit by bit: the same request must give the same logits. Some cannot. Another
kernel, another order of a sum or another device rounds differently, and from then on no reply is bit-identical. This
check answers the question that is left: **is the output still as good, or did I add a bug?**

It is a test tool. With its settings empty, a server does the same work and gives the same bits as without it. What
stays is a few empty fields in memory: 88 bytes a server and 24 bytes a request, on each box.

- [What it measures](#what-it-measures)
- [Run it](#run-it)
- [Read the report](#read-the-report)
- [A worked example](#a-worked-example)
- [What it cannot tell you](#what-it-cannot-tell-you)
- [How it works inside](#how-it-works-inside)

## What it measures

At every word the model gives each of its 129,280 tokens a chance. The **KL divergence** says how far one list of
chances is from another, in nats. 0 means the two lists are equal. 0.001 means you would hardly ever notice. 1 means
that the second list is seriously wrong about that word.

**Why not compare replies?** Because replies part for harmless reasons. At some word two tokens are almost equally
likely, a rounding tips it, and from there the two texts are different texts. I measured it on my pair with eight greedy
replies: when I added nothing but a rounding error to the same server, the replies shared only 54 to 58 % of their words
with the plain ones. Different replies prove nothing, and equal replies on a few prompts prove little.

**So the text is fixed.** The server gets a prompt and then a text that is already written, and is made to accept it
word by word, whatever it would have said (this is called teacher forcing). At each position the check keeps what the
model thought of the next word. Two servers see the same words before each position, so a difference in one place cannot
send them down different texts.

**How much KL is too much?** No fixed number is right: it depends on the text and the model. So the check measures it.
It runs the reference server again, twice, with a **nudge**: before every layer a quarter of the values goes one step of
the bf16 format up or down, about 0.26 % of the whole. That is what one more harmless rounding does. If your change is
just another rounding, its KL looks like the nudged runs'. If it is a bug, it stands out.

| Run | What it is |
|---|---|
| `a` | the reference: your configuration as it is |
| `b` | the build or the setting under test |
| `c1`, `c2` | `a` with the nudge, two different patterns |

## Run it

You need a pair that already serves (see [BUILD_AND_RUN.md](../tools/dsv41-hip/BUILD_AND_RUN.md)), with a build that
contains this tool. If you compare two builds, both must contain it. On node1 you also need Python with `numpy` and
`tokenizers`.

**Your own server is down meanwhile.** Four servers start one after another. On my pair the server was away
for 9 minutes with the short check and 12.5 with the long one. About 45 seconds of each start is loading weights.

**1. Make the texts, once.** Four books come from Project Gutenberg, all four in the public domain in the United States.
Check your own country's rules if you are elsewhere. Save the plain text files under these names:

| File | Book | Page |
|---|---|---|
| `g2413.txt` | *Madame Bovary*, in English (tr. Eleanor Marx Aveling) | <https://www.gutenberg.org/ebooks/2413> |
| `g15532.txt` | *Novelas Cortas*, Pedro Antonio de Alarcón, in Spanish | <https://www.gutenberg.org/ebooks/15532> |
| `g17489.txt` | *Les misérables*, volume I, in French | <https://www.gutenberg.org/ebooks/17489> |
| `g1342.txt` | *Pride and Prejudice* | <https://www.gutenberg.org/ebooks/1342> |

```sh
python3 tools/dsv41-hip/kl/texts.py MODEL_DIR/tokenizer.json BOOKS_DIR TEXTS_DIR
```

The other texts are a file of Python's own library, the kernel header `/usr/include/linux/videodev2.h` (Debian and
Ubuntu: `linux-libc-dev`) and made-up numbers. This repository holds none of the texts, only the program that cuts them.
The result is `quick.json` (2,000 positions) and `normal.json` (10,000 positions of 8 texts). Two machines can cut
slightly different ones, because their Python and header differ. That does not matter: one run of the check uses one
file.

**2. Stop your server.** The check takes both boxes' GPU locks, and refuses to go on when they are taken.

**3. Run it,** on node1. To test a setting:

```sh
tools/dsv41-hip/kl/run.sh TEXTS_DIR/normal.json my-test path/to/serve.conf SETTING=1
```

To test another build, which must be deployed in the same place on both boxes:

```sh
tools/dsv41-hip/kl/run.sh TEXTS_DIR/normal.json my-test path/to/serve.conf --build '$HOME/strixfold/OTHER'
```

`run.sh` only reads your `serve.conf`. It writes four copies with what the check needs: port 18097 on 127.0.0.1
(`KL_PORT` changes it), no prompt cache, no API key, at least two streams, 16 rows a round and room for the longest text
(31,000 tokens and more). The port must be free, and no path may have a space. They also get a run directory of their
own, so your own last run stays the latest one. The name (`my-test`) must be new.

When a run fails, when you press Ctrl-C, or when `run.sh` gets TERM or HUP, it stops both servers and gives the GPU
locks back before it ends. That can take a few minutes. If it cannot confirm that, because a box no longer answers, its
last lines say `CLEANUP FAILED`, and on which box to look. That box keeps its lock, for at most an hour. One server may
take 30 minutes (`RUN_S=1800`). After that it is stopped in the same way, and the check ends.

Nothing on the boxes watches over `run.sh` itself. If it is killed with SIGKILL, or if node0 can no longer be reached, a
server and a lock can stay behind. This shows them, on each box (use `rank1.pid` on node1):

```sh
cat ~/tfp/qual/kl/my-test/runs/*/rank0.pid ~/tfp/qual/locks/kl-my-test-*.pid | xargs -r ps -o pid,stat,args -p
systemctl --user list-units 'tfp-rank*'    # only with SPAWN_UNIT=1
```

End what is still there with `kill PID`: the server first, then the lock, which is a `sleep`.

**4. Read the answer.** Everything is in `~/tfp/qual/out/kl-my-test`: `report.txt`, `report.json`, the four
configurations, the logs, and the runs themselves (about 550 MB for `normal.json`). Node0 keeps another copy of the runs
in `~/tfp/qual/kl/my-test`. Delete both when you are done. To compare again without the pair:

```sh
python3 tools/dsv41-hip/kl/kl.py a.out b.out c1.out c2.out --texts texts.json --tokenizer MODEL_DIR/tokenizer.json
```

With `--tokenizer` the worst positions are shown with the words before them.

**Then start your own server again,** also after a check that failed or was stopped. `run.sh` does not do it.

## Read the report

The last line is the answer:

| Answer | Exit code | Meaning |
|---|---|---|
| `SAME` | 0 | `b` cannot be told from one more rounding |
| `DIFFERENT` | 1 | `b` differs from `a` by more than a rounding does, and the line says in what |
| `LOOK` | 1 | no broad difference, but single positions are far worse than anything the nudge did: read them |
| `BROKEN` | 2 | the runs cannot be compared: a missing position, a logit that is not finite, other texts, another run `a`, a nudge that was off |
| `NOT ENOUGH` | 3 | nothing was found, but the run is too thin to say `SAME`, and the line says why |

`SAME` needs at least 5 texts, 1,500 positions and two nudged runs. All six questions below must have been asked, and
the control must say `SAME`. The tokens kept must be enough too (`kept too little?` below). A control that says
`DIFFERENT` turns `SAME` and `LOOK` into `NOT ENOUGH`. A `DIFFERENT` stays one, but then don't trust it before you have
run the check again.

Above it, from the most useful down:

- **`b's mean KL / the nudged runs'`**, the ratio. Near 1 is what you want. Under 1 is fine too: `b` rounds less than
  the nudge. The **95 % interval** beside it says how sure that is. If it reaches up to 1.3, an error that adds 30 %
  could still hide.
- **`whole text`**: the same ratio for each text alone, and for all texts without that one. The interval and the `p`
  below take blocks of 100 positions for independent. An error that lasts through a whole text breaks that, and then
  both look surer than they are. So look here too: if the ratio hangs on one text, the interval is too narrow. With
  eight texts this is something to read, not a test. How much can it matter? I gave the stored `normal.json` runs an
  error that lasts through each text (derived, 200 trials each). With none, 3 of 200 harmless runs came out `DIFFERENT`.
  When it made a text's KL about 10, 20 or 30 % larger or smaller, 8, 18 and 30 did.
- **`is b worse than one more rounding?`**: six questions, among them the typical size, the sum, the worst 1 %, whether
  it grows along a text, and whether one kind of row or one text is worse. For each one the names of the runs are drawn
  anew 20,000 times in blocks of 100 neighbouring positions, and `p` is how often chance alone looks this bad. An arrow
  marks a `p for all` under 1 %. Chance raises a false alarm about once in a hundred checks.
- **`control`**: the same questions about `c1` against `c2`, and about `c2` against `c1`. It must say `SAME`. If it does
  not, don't trust this run.
- **`b EQUALS a`** appears when every value kept is the same. Then the change is bit-exact on these texts, or it was
  never active. The log of `b` tells which.
- **`the likeliest token`**: how often the run's best word is `a`'s best word. Compare `b` with `c1` and `c2`, not with
  100 %.
- **`b's 20 worst positions`**: where to look first. A bug often shows as many positions of one text, one row of the
  round or one round size. Rounding shows as single words where two choices were nearly equal, bad in the nudged runs
  too.
- **`kept too little?`**: only the 1,024 likeliest tokens are kept, the others as one lump. This line measures what that
  hides, on positions whose whole logits were kept. It should be a small part of the noise.

`SAME` with a wide interval is a weak answer. Run `normal.json` before you believe it.

## A worked example

I built this to judge a port of the decode rounds to an NVIDIA card, whose arithmetic rounds differently. The
numbers are measured, one run each, on two MS-S1 MAX (gfx1151, 128 GB) with the 1214 EXL3 pack (31507125), on
2026-12-29, with an earlier build than the one this page comes with. `b` is the port.

| `normal.json`, 10,000 positions in 1,120 rounds | `b` | `c1` | `c2` |
|---|---|---|---|
| Mean KL, nats | 0.00320 | 0.00342 | 0.00309 |
| Median KL, nats | 0.0000024 | 0.0000025 | 0.0000028 |
| Largest KL, nats | 3.86 | 5.13 | 1.91 |
| Same likeliest token as `a` | 98.66 % | 98.59 % | 98.55 % |

The ratio was 0.982 (95 % interval 0.854 to 1.116), and the answer `SAME`. The short check had said 0.967 (0.795 to
1.116). By whole text the ratio went from 0.545 (the kernel header) to 1.269 (numbers). Without any one text it stayed
between 0.902 and 1.000, so no single text decides the answer.

These two runs were stored in an earlier file format. I converted them for this version of `kl.py`, which adds the runs'
numbers and nudges and two checksums. So for these runs those prove nothing. All other checks ran on them as usual.

Look at the largest KL. 3.86 nats at one position sounds terrible. It is a column of made-up numbers, where the
model can only guess, and the nudged runs have positions like it: 5.13 in `c1`. Without the nudged runs I would have
hunted a bug that was not there.

## What it cannot tell you

- **`SAME` is not a proof.** It says that this change did no more harm than a rounding, on these texts, down to the size
  the interval gives. A bug that is smaller than the noise, or that needs a case these texts don't have, stays unseen.
  Keep your other tests: kernels against known values, and bit-identical replies wherever they can be had.
- **It checks decode rounds only.** Prompts are read by all four runs, but the check does not look at that by itself.
- **It does not check the drafter.** The words are forced, so no draft is ever judged. A broken drafter makes a server
  slow, not wrong, and this check will not notice.
- **It does not check the short ways of the output head.** Forced rounds always bring all the logits to the host.
  `HEAD_ARGMAX`'s exchange of the best tokens is not used in them.
- **The nudge is a choice.** One bf16 step on a quarter of the values, before every layer, is about what one honest
  change of rounding does. A change that rounds much more than that can come out `DIFFERENT` without being a bug. Then
  you decide whether you want it.
- **Nudged rounds take another way through the engine:** no HIP graphs, and no folded collectives. Both are meant to
  give the same bits. To see it on your pair, run the check with `NUDGE=same` as the setting under test. It takes that
  way and changes nothing, so the report must say `b EQUALS a`. On my pair it did: one run with `quick.json`, 2,000
  positions, the KL was 0 at every one. Nudged rounds are also slower, so don't read speed from `c1` and `c2`.
- **The texts are eight,** in English, Spanish, French, code and numbers. No chat, no tools, no pictures.

## How it works inside

Settings, all described in [serve.conf](../tools/dsv41-hip/serve.conf). `serve_lib.sh` refuses them in the deployment's
own `serve.conf` and with any `SERVE_HOST` but 127.0.0.1:

- `FORCE` (rank 0): the texts' file. A request whose prompt is one of the file's gets that text's tokens as forced
  drafts, and all of them are kept. They run through the normal decode rounds, in windows of the rows the file asks for,
  up to 16. So every round size meets every part of every text, and two texts can share rounds. Any other request is
  served as usual.
- `FORCE_OUT` (rank 0): the results. A JSON line padded to 4,096 bytes, then one record for each position in the order
  of the file: 64 bytes of `Meta` (`zig/src/families/dsv41/forced.zig`), the 1,024 likeliest tokens and their log
  chances. Beside it, `FORCE_OUT.full` starts with the same line and has the whole logits of every 23rd (`quick.json`)
  or 61st position. The line has a random number for the run, the number of the run `a` it goes by, its nudge, and a
  checksum of every text, position and next token. `kl.py` refuses files that do not belong together, and two nudged
  runs with the same seed.
- `FORCE_REF` (rank 0): run `a`'s `FORCE_OUT`. The run then keeps the chances of `a`'s tokens, so that both lists are
  over the same tokens. Each record also keeps a checksum of those tokens, and `kl.py` refuses runs that were made
  against another `a`. A file of other texts, or one with a record that is not whole, is refused at the start.
- A result that cannot be written, on a full disk for example, ends both ranks with an error.
- `NUDGE` and `NUDGE_SEED` (both ranks, compared in the handshake): `zig/src/families/dsv41/nudge.zig`. Both ranks hold
  the same values and change them alike.

The texts' file is `{"k": 1024, "full_every": 61, "texts": [{"name", "group", "prompt": [ids], "tokens": [ids], "rows":
[16, 8, ...]}]}`. Texts of one `group` are sent at the same time, at most 32. You can write your own: longer ones, or
the kind of text your change could hurt. A text of n tokens gives n - 1 positions.

`python3 tools/dsv41-hip/test_kl.py` tests the tools without a pair (it needs `numpy`): made-up runs with a known
answer, among them planted errors that must be found and pure noise that must not be flagged.