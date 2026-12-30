# DeepSeek-V4.1-Flash-1214

DeepSeek-V4.1-Flash-1214 is DeepSeek's December release of the model StrixFold serves. It has the same architecture,
config and tokenizer as 1017; the weights are new. StrixFold serves it with no engine change, from
[nixlab's EXL3 pack](https://huggingface.co/nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw) at revision `31507125`
(2.91 bpw), whose layout follows the 1017 pack's. What you need is a different checkpoint lock for the input tools, a
new input bundle and a new vision sidecar.

nixlab first published the pack as `307f7d7c` (2.9 bpw). On 2026-12-15 they rewrote the repository's history and
republished it as `31507125`, recalibrated, with a few more bits in places (below). `307f7d7c` no longer downloads.
Its lock, `locks/nixlab-1214-307f7d7c.json`, stays only to re-verify copies made before then; use
`locks/nixlab-1214-31507125.json` for anything new.

## What differs from 1017

I compared the safetensors headers of all four checkpoints (both DeepSeek releases, both EXL3 packs) and hashed the
tensors that matter here one by one.

| Part | 1214 against 1017 |
| --- | --- |
| Config, tokenizer, `inference/model.py` | the same files |
| Trunk weights | all new; nixlab's two revisions have the same tensors, names and dtypes, and differ only in bits. In `31507125`: routed experts 3 bpw, but gate/up 2 in layers 18-24; shared experts 5; attention 5, 6 in layers 0 and 39; indexer `wk` 8 and `wq_b` 6; the Engram `wkv` of layers 1 and 14 6; head 6. The 1017 pack and nixlab's `307f7d7c` had routed experts 2 in all three projections of layers 18-22 (3 in 23-24), shared experts 4 in layers 11-29 (the down projection in 11-28), and 5 for those 6 bpw projections except layer 0's `wkv`/`wq_a` (already 6) and layer 14's Engram `wkv` (4) |
| Drafter (`mtp.0`-`mtp.2`) | new weights; its 46 dense projections are 4 bpw in nixlab's pack (6 in LibertAI's 1017 pack); experts 4 bpw in both |
| Vision tower and aligner | retrained: all 266 tensors differ. nixlab's copies are DeepSeek's, byte for byte |
| Image routing biases (`ffn.gate.bias_vl`) | unchanged: `gate_bias_vl.safetensors` comes out the same file (`4745da4b...`) |
| Routing biases (`ffn.gate.bias`) | unchanged; nixlab keeps the trunk's in F32 as DeepSeek ships them (LibertAI's are F16; the engine reads both) |
| Engram shards 47/48 | new tables, the same names, shapes and offsets |
| Extra tensors | nixlab's pack has four `layers.{2,8,14,20}.attn.compressor.ape` (exllamav3 1.7.4). All four are zero and DeepSeek's reference has no such weight, so nothing reads them |

The tensor count is 192,499 (1017: 192,495, the four `ape`), with 47,900 EXL3 tensors. Every K2 has its kernels
already: the kit has K2 8 kernels both for dense projections and for the routed experts, so the drafter's 4 bpw
projections need nothing new. The same holds for `31507125`'s bits: the expert kernels take a K2 per expert and per
projection (a layer whose gate/up and down differ takes one launch per K2), and the dense kernels cover K2 12.

## Setting it up

The steps are [GETTING-STARTED.md](GETTING-STARTED.md)'s, with 1214's files, its lock and its vision assets. The
commands below make the 1M-token inputs (`R=1048576`, as in GETTING-STARTED's
[Longer context](GETTING-STARTED.md#longer-context)); leave `R` out of `prepare_inputs.sh`, and the last argument out
of `verify_inputs.sh`, for the default 65,536 rows. On node1, from your checkout:

1. Download, and copy to node0 (it checks its own copy of the inputs against them):

   ```bash
   ~/venvs/tfp-inputs/bin/hf download nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw \
       --revision 31507125e81c6f4709b224d39955f99691da8576 --local-dir ~/models/tf-port/nixlab-1214-2.91bpw-31507125
   ~/venvs/tfp-inputs/bin/hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
       model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
       --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --local-dir ~/models/tf-port/ds1214-1589ebaa
   ssh node0 mkdir -p models/tf-port
   rsync -a ~/models/tf-port/nixlab-1214-2.91bpw-31507125 ~/models/tf-port/ds1214-1589ebaa node0:models/tf-port/
   ```

   That is 211 GB and 203 GB. The 1017 Engram shards do not work with 1214's weights: use 1214's.

2. Prepare the inputs with the 1214 lock and check node1's copy. `TFP_INPUT_LOCK` names the lock; it must lie inside
   the input tools' directory. Without it the tools check against the 1017 pack, as before.

   ```bash
   export TFP_INPUT_LOCK=$PWD/tools/dsv41-hip/locks/nixlab-1214-31507125.json
   R=1048576
   B=~/models/tf-port/inputs-tp2-nixlab1214-31507125
   tools/dsv41-hip/prepare_inputs.sh ~/models/tf-port/nixlab-1214-2.91bpw-31507125 ~/models/tf-port/ds1214-1589ebaa $B $R
   H=$(sha256sum $B/inputs_manifest.json | cut -d' ' -f1); echo $H
   rsync -a --exclude rank1/ $B node0:models/tf-port/
   tools/dsv41-hip/verify_inputs.sh $B 1 ~/models/tf-port/nixlab-1214-2.91bpw-31507125 ~/models/tf-port/ds1214-1589ebaa \
       $H $((R - 49))
   ```

   Each required file is authenticated against the lock's manifests (an LFS file by its SHA-256, a git file by its
   blob id, both as the Hub lists them), and the tensor count and K2 histogram must be the pack's. A 1017 file, or a
   1214 file from another pack, stops it there. The verify report records which lock it used.

3. Vision assets, if you serve images. DeepSeek retrained the tower, so the 1017 sidecar must not be reused. Make the
   sidecar from the 1214 pack and copy it to node0, which runs the tower. `--expect` is the identity of DeepSeek's own
   1214 tower (I hashed it from DeepSeek's shards), so anything else is refused:

   ```bash
   python3 tools/dsv41-zig/kit/make_vision_sidecar.py ~/models/tf-port/nixlab-1214-2.91bpw-31507125 \
       ~/models/tf-port/vision-nixlab1214-31507125 --expect 83509aecc36dc4adf053ca2721b3a687059f578536885e08f668a7ff6bbef238
   rsync -a ~/models/tf-port/vision-nixlab1214-31507125 node0:models/tf-port/
   python3 tools/dsv41-zig/kit/make_bias_vl.py ~/models/tf-port/nixlab-1214-2.91bpw-31507125 $B/kit/vision/gate_bias_vl.safetensors
   ```

   The image routing biases did not change: `make_bias_vl.py` prints `4745da4b...`, the same file as 1017's, so
   `VISION_BIAS_SHA256` stays. It goes into the kit before the deploy, so both boxes get it.

4. Deploy with the new kit, then check node0's copy with the same lock (the deployed copy of it, set inside the remote
   command):

   ```bash
   C=$(git rev-parse HEAD)
   tools/dsv41-hip/deploy_rank0.sh --native zig-out/native-hip --bin-commit $C --ds-kit $B/kit
   tools/dsv41-hip/deploy_rank0.sh --host local --native zig-out/native-hip --bin-commit $C --ds-kit $B/kit
   ssh node0 mkdir -p tfp/bin && scp zig-out/bin/tf-dsv41-check node0:tfp/bin/
   ssh node0 "TFP_BIN=\$HOME/tfp/bin TFP_INPUT_LOCK=\$HOME/tfp/deploy/current/tools/dsv41-hip/locks/nixlab-1214-31507125.json \
       ~/tfp/deploy/current/tools/dsv41-hip/verify_inputs.sh ~/models/tf-port/inputs-tp2-nixlab1214-31507125 0 \
       ~/models/tf-port/nixlab-1214-2.91bpw-31507125 ~/models/tf-port/ds1214-1589ebaa $H $((R - 49))"
   ```

5. In your configuration, on both boxes:

   ```
   BUNDLE='$HOME/models/tf-port/inputs-tp2-nixlab1214-31507125'
   BUNDLE_SHA256=<$H>
   ENGRAM_DIR='$HOME/models/tf-port/ds1214-1589ebaa'
   VISION_DIR='$HOME/models/tf-port/vision-nixlab1214-31507125'
   VISION_SUMS_SHA256=<$V>
   ```

   where `$V` is the sha256 of the tower sidecar's `SHA256SUMS`, the same value on both boxes:

   ```bash
   V=$(ssh node0 sha256sum models/tf-port/vision-nixlab1214-31507125/SHA256SUMS | cut -d' ' -f1); echo $V
   ```

   A picture setup without it does not start (`MODALITIES=text_image needs VISION_SUMS_SHA256`). It goes into the plan
   text with the routing biases' hash, so sf-disk keeps prompt states made with another tower apart. A new tower needs a
   new value.

   and `CONTEXT` at most `R - 49`. sf-disk keeps each bundle's prompt states apart (its namespace holds the bundle's
   and the Engram's identities), so `PROMPT_DISK_DIR` can stay; a new folder only makes the old states easy to delete.
   The chat template stays the pinned one. 1214 ships a `chat_template.jinja` of its own, but DeepSeek's 1214
   `encoding.py` renders the same prompt text as 1017's in all 21,360 cases I compared (tools, thinking, efforts,
   multi-turn, images), so the bundle's template needs no change.

Going back to 1017 is the old values of those lines and a deploy with the old kit.

## LibertAI's pack

[LibertAI's EXL3 pack](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw) at revision
`1968c029` is the other 2.9 bpw pack of 1214. Its EXL3 tensors follow the same layout, and it differs from nixlab's in
three places. The input tools read each one as the engine needs it, exactly or not at all:

| Part | LibertAI's 1214 pack | What the input tools do |
| --- | --- | --- |
| Indexer `wk` (layers 2, 8, 14, 20) and Engram `wkv` (layers 1, 14) | dense F16 copies of DeepSeek's weights, not EXL3 | narrow them to BF16, refusing any value BF16 cannot hold (none in this pack); the engine runs them as dense BF16 projections |
| Engram `q_weight` / `k_weight` | BF16 (nixlab and 1017: F32) | widen them to F32, exact |
| DSpark Markov head | its training names, `markov_head.markov_w1` / `markov_w2` | read them as the released `markov_head.embed` / `head` |

The F16 copies are DeepSeek's values except where those are too small for F16's normal range. Against DeepSeek's own
weights, 0.06-0.17% of each indexer `wk` and 0.002-0.02% of each Engram `wkv` differ, every one of them smaller than
8e-6 in magnitude; 3,702 tiny `wkv` values and one `wk` value became zero. Apart from those projections, the rank
caches come out byte for byte the same as from this pack with DeepSeek's exact `wk`, `wkv` and Engram `q`/`k` put in
(checked entry by entry).

The setup is the steps above with this pack and its lock. The Engram shards are the same:

```bash
~/venvs/tfp-inputs/bin/hf download LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw \
    --revision 1968c029b952217428c9639e68a91e0279e6f138 --local-dir ~/models/tf-port/libertai-1214-1968c029
export TFP_INPUT_LOCK=$PWD/tools/dsv41-hip/locks/libertai-1214-1968c029.json
```

The dense projections cost prompt speed. On our pair, prompt reading at 23K-47K tokens ran at 1,285-1,291 tok/s,
against 1,426-1,430 for LibertAI's 1017 pack, whose indexer `wk` and Engram `wkv` are EXL3. Decode was the same at
short context and held up better past 65K (69 against 65 tok/s at 130K). Images were not tested with this pack.

## Results

My pair: two Minisforum MS-S1 MAX, two USB4 cables, ROCm 10.0. The engine was main `89dd6b715` with my pull requests
#67, #75, #76, #80, #81 and #91 merged, the same engine code for both models (I haven't measured 1214 on plain main).
Both runs used one `serve.conf` (1M context, four streams, drafts on, images on, `L2_PREFETCH=1`,
`ENGRAM_ROW_CACHE_MIB=512`) apart from the model lines above, the deployment directory, and an empty `PROMPT_DISK_DIR`
of each run's own. The same suite ran against each model:

| | 1017 | 1214 at `307f7d7c` |
| --- | --- | --- |
| 54K OpenCode turn, cold: prompt / decode | 1,355 / 65.9 tok/s | 1,391 / 70.5 tok/s |
| 76K turn, cold: prompt / decode | 1,386 / 82.2 tok/s | 1,385 / 81.6 tok/s |
| 278K turn, cold: prompt / decode | 1,306 / 46.8 tok/s | 1,350 / 51.1 tok/s |
| Resumed, first token at the server, 54K / 76K / 278K | 0.91 / 0.67 / 1.62 s | 0.97 / 0.68 / 1.67 s |
| Four streams at once, delivered | 76.1 tok/s | 75.6 tok/s |
| Draft acceptance on the real turns | 76.2% | 76.5% |
| Short code prompt, temperature 1 | 69.5 tok/s, 70.2% accepted | 55.0 tok/s, 57.2% accepted |
| Short code prompt, greedy | 76.3 tok/s, 78.4% accepted | 102.2 tok/s, 95.6% accepted |
| Short chat prompt, temperature 1 / greedy | 52.9 / 57.0 tok/s | 54.3 / 55.6 tok/s |

Both models also passed the same checks: drafts on and off give the same text (greedy and seeded, up to a 54K
prompt), OpenCode tool calls (parallel and multi-turn, OpenAI and Anthropic APIs), five image prompts, thinking and
every `reasoning_effort`, and no errors in either rank's log.

The short code prompt at temperature 1 is the one case that got slower. All three seeds were lower, and I can't
tell whether that is the 4 bpw drafter or how 1214 samples that prompt; on real turns acceptance did not drop.

Those numbers are for nixlab's first upload (`307f7d7c`). I ran the same suite again for the republished pack
(`31507125`) against the first one, on one engine build (my deployment of main plus the image placeholder fix), with
one `serve.conf` apart from the bundle lines and a fresh `PROMPT_DISK_DIR` for each run. "Accepted" is the share of
proposed draft tokens the model kept; the short prompts are the median of three runs:

| | 1214 at `307f7d7c` | 1214 at `31507125` |
| --- | --- | --- |
| 54K OpenCode turn, cold: prompt / decode | 1,381 / 74.1 tok/s, 77.6% accepted | 1,248 / 60.2 tok/s, 62.4% accepted |
| 76K turn, cold: prompt / decode | 1,270 / 80.8 tok/s, 82.2% accepted | 1,089 / 79.7 tok/s, 81.8% accepted |
| 278K turn, cold: prompt / decode | 1,351 / 48.7 tok/s, 54.6% accepted | 1,350 / 50.9 tok/s, 58.6% accepted |
| Resumed, first token at the server, 54K / 76K / 278K | 0.89 / 0.65 / 1.63 s | 0.91 / 0.66 / 1.65 s |
| Four streams at once, delivered | 72.9 tok/s, 76.8% accepted | 73.1 tok/s, 75.2% accepted |
| Short code prompt, temperature 1 | 57.1 tok/s, 56.9% accepted | 59.2 tok/s, 65.6% accepted |
| Short code prompt, greedy | 103.7 tok/s, 95.6% accepted | 71.0 tok/s, 76.1% accepted |
| Short chat prompt, temperature 1 / greedy | 55.0 / 56.4 tok/s | 51.8 / 52.5 tok/s |
| Acceptance over every drafted reply of the suite (thinking on / off) | 76.4% / 66.5% | 71.4% / 64.8% |
| Time per decode round, single-stream replies with drafts on | 49.6 ms | 50.2 ms |

The new pack passed every check the first one did (56 of 56). The weights changed, so the two packs write different
text, and every row above compares replies that are not the same tokens. The cold prompt rates moved a lot between
two runs of the same pack (the 76K turn gave 1,089 and then 1,379 tokens/s), so I read nothing into them. A decode
round took about as long with either pack, so the higher bits cost little if anything; what changed is how many
draft tokens the 1214 drafter gets accepted, a few points lower in total and most on the 54K turn and the greedy code prompt. A second run
of the new pack gave byte-identical text for every deterministic reply, and the same acceptance over the single-stream replies (67.4% and 67.5%).

## Known limits

- DeepSeek's 1214 `encoding.py` tokenizes text that happens to spell a special token as plain text, wherever it sits
  (messages, tool calls and results, schemas), except eight grounding markers it keeps special in the assistant's own
  text. StrixFold's tokenizer, like 1017's reference, still reads such text as the special token, except the image
  placeholder, which a text-only request escapes. This matters only when a prompt contains those spellings literally.
- `tools/strixfold/doctor.py` checks the downloads against the 1017 pack's file list. Before your 1214 inputs are
  made, it reports the 1214 files as missing; once the bundle's check has passed, its report is right.
- Replies to a prompt of a few tokens ("Hi", "Hello") often come out garbled, mostly without thinking: `Hello! How can#
  can I help you today?`. That is the model's own too: a later token gets routed to experts it keeps for the first one
  ([sglang#58929](https://github.com/sgl-project/sglang/pull/58929)). `NON_BOS_GUARD=1` in `serve.conf` keeps them for
  the first token only; it is off by default, since any reply can change with it.
- A discussion on DeepSeek's 1214 repository reports a regression with several borderless single-colour pictures in
  one prompt. That is the model's own, not StrixFold's; my image checks used outlined shapes and a chart.

## Credit

[nixlab](https://huggingface.co/nixlab) and [LibertAI](https://huggingface.co/LibertAIDAI) made the EXL3 packs from
[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). StrixFold
redistributes none of them: the locks hold their files' names, sizes and hashes only.
