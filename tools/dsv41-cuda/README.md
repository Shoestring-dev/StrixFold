# Tests of the card's kernels

Tests for `zig/kernels/cuda/dsv41_card/`, each kernel alone: no engine, no iGPU, no second machine. Python with numpy and
ml_dtypes, `nvcc` (12.0 or later; I used 13.3), a C compiler, and for most of them an NVIDIA card of sm_86 to sm_89. They talk to `libcuda.so.1` through
`cuda.py`, so there is no torch.

```
tools/dsv41-cuda/run.sh cpu        # no card: the headers as C99, their launch checks, extract.py on made-up files
tools/dsv41-cuda/run.sh nomodel    # a card, no weights: link, head, index, attention (with drawn norms and sinks)
TF_CARD_WEIGHTS=DIR tools/dsv41-cuda/run.sh all    # the linears, residual state, router and shared expert too
```

| Variable | |
|---|---|
| `TF_CARD_WEIGHTS` | the folder `extract.py` wrote |
| `TF_CARD_OUT` | build products and logs; by default a folder under `/tmp` |
| `TF_CARD_SM` | whose code to run. By default the card's own: sm_86 on an RTX 3080, sm_89 on an RTX 4090. `86` runs a 3080's code on a later card, `86,89` is one full pass of each |
| `TF_CARD_LOCK` | a file to lock around tests that time a wait or fault on purpose, if other programs use the card |
| `PYTHON` | the interpreter |

## Weights

The tests read about 6.5 GB of a model's weights, without the experts. They come from the two rank caches. Make those from the
model's folder, one for each rank, on a machine that has it (each file holds half of the model):

```
zig-out/bin/tf-dsv41-rank-cache MODEL_DIR CACHE_DIR 0 2
zig-out/bin/tf-dsv41-rank-cache MODEL_DIR CACHE_DIR 1 2
python3 tools/dsv41-cuda/extract.py CACHE_DIR/rank0of2-*.bin CACHE_DIR/rank1of2-*.bin DIR
```

A pair that serves the model may already have these files, one on each machine. Both have to be on one machine for `extract.py`. It only
reads them, tells the ranks apart by what the files hold, and refuses a damaged or incomplete one before it writes anything.

## What each one checks

| Test | Weights | Checks | Must fail |
|---|---|---|---|
| `guards_test.c` | no, and no card | every header's `*_ok` on the CPU: a round's launches pass | about 150 wrong launches refused |
| `dense/plan_test.c` | no, and no card | `dense.h`'s guards and add helpers | wrong and overfull launches refused |
| `extract_test.py` | no, and no card | `extract.py` on made-up caches | 17 damaged or incomplete ones refused |
| `link/link_test.py` | no | bytes, bounds, order and epochs of waits and publishes; waits that expire; faults; the `*_ok` refusals (CPU) | 2 builds, 15 wrong launches refused |
| `route/t_head.py` | no | greedy token and candidates against numpy, ties and NaNs included; the check for NaNs and infinities | 4 builds |
| `index/t_index.py` | `wts` only | scores against fp64 and the iGPU's arithmetic (`ref.cu`), the selection against numpy, far pool rows, the short index | |
| `index/broken.py` | no | | 12 builds |
| `attn/test.py` | optional | attention, norms, key/value stores and RoPE against fp64; the stores' bytes; ring limits, a round in two groups too | 7 builds, 3 controls |
| `dense/run.sh test` | yes | weights read back through the kernel, every one of a tensor up to 8,192 columns, a sample of rows of the wider ones (`wq_b`, Engram, the head); error against fp64; the pair launch against two launches; `litmus.cu` | |
| `dense/run.sh broken` | yes | | 6 builds, each by the checks meant for it |
| `mix/t_mix.py` | yes | the residual state against fp64 and against the HIP kernels' arithmetic on the CPU (`hipemu.c`); alignment limits; the sm_86 against the sm_89 build, on a card that runs both | 6 builds, 2 controls, a fault for every misaligned field |
| `route/t_route.py` | yes | the 40 real gates against fp64, exact ties | 4 builds, 1 control |
| `route/t_shared.py` | yes | the shared expert's activation, sums, casts, copies past 4 GiB, launch checks (`valid.c`, CPU) | 4 builds |
| `fill/fill.py check` | yes | a prompt chunk of 2,048 rows through six layers, every output of every launch against fp64 (`ref.py`); the same bits for five other cuts and with inputs in host memory | |
| `fill/fixtures.py exact` | yes | sums whose right answer is known: sparse rows through the linears, exact index weights | |
| `fill/fixtures.py broken` | yes | | 19 builds, each by the check meant for it |

Nearly every test also asks that a row's bits do not depend on the other rows of its launch, and that 20 repeats agree.

A build broken on purpose is a copy of the kernels with one edit (`cuda.py variant`). An edit whose text is not in exactly one
place stops the test, so a changed kernel cannot make it pass by accident.

`dense/litmus.cu` shows why the pair launch has its fence. It counts loads that return an old value after a wait, with and without it.
