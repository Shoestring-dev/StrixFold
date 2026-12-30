# Running agents on StrixFold: tool calls and repeat loops

StrixFold serves the OpenAI chat API, so any agent harness that speaks it can drive DeepSeek-V4.1-Flash on the pair. One
problem showed up in our own harness after a few days of agent work; we haven't seen it since the fixes below.

## The symptom

The agent writes the same few steps over and over, each with the same tool call:

```
Let me search for the config file.
Let me check the logs.
Let me search for the config file in the project.
Let me check the recent logs.
Let me search for the config file.
...
```

It runs until the harness's step or call limit, then ends on one more "Let me…" line instead of an answer.

## What caused it

- **Greedy decoding.** Our harness sent `temperature: 0` on every request. With the same context shape each step, the
  model picks the same plan and the same calls again, and nothing breaks the cycle. A harness that sends no
  `temperature` at all is in the same place: it gets the server's, and the shipped `serve.conf` has `TEMPERATURE=0`.
- **No repeat detection.** A call identical to an earlier one ran again and returned the same result, and nothing told
  the model it was repeating itself.
- **The last request's wording.** When the limits were reached, the harness took the tools away and asked for an
  answer, and the model wrote its next plan line.

## What fixed it

1. **Sample turns that use tools.** Send `temperature: 0.6` with `top_k` and a fresh `seed` on each request:

   ```json
   {"model": "dsv41", "temperature": 0.6, "top_k": 40, "seed": 918273645, "tools": [...], "messages": [...]}
   ```

   - The engine samples only with `top_k` set, from 1 to 56. A temperature above 0 without it is refused with HTTP 400.
   - Without `seed` the server derives the seed from the prompt, so the same prompt returns the same text at any
     temperature. A new seed per request keeps steps from repeating word for word.
   - Plain chat without tools can stay at `temperature: 0`.

   For a harness that sends a temperature but no `top_k` or `seed`, and that you can't change, two settings in
   [`tools/dsv41-hip/serve.conf`](../tools/dsv41-hip/serve.conf) do it on the server:

   - `TOP_K_MAX=56`: a sampled request without `top_k` (or with 0) gets 20, and one above 56 gets 56, instead of a 400.
   - `SEED_RANDOM=1`: a sampled request without `seed` gets a fresh one.

   A `top_k` or `seed` the request sends itself is kept either way. For a harness that sends no temperature either, set
   the server's too: [Settings for daily use](#settings-for-daily-use).

   What it costs, measured on our pair (drafting on, thinking off, 300-token replies, two runs each):

   | | temperature 0 | temperature 0.6, top_k 40 |
   |---|---:|---:|
   | Code | 59.6 tok/s | 59.2 tok/s |
   | Prose | 45.1 tok/s | 41.3 tok/s |

   The code prompt was "Write a Python function that parses an ISO 8601 duration like P3DT4H5M into seconds, with
   docstring and three tests." and the prose prompt "Explain to a new homeowner how a heat pump works and when it is
   cheaper than a gas furnace." Sampling lowers how often drafted tokens are accepted, so the cost grows with the
   temperature. `DRAFT_TEMPERATURE` in serve.conf (or a request's `draft_temperature`) draws the drafts with the same
   noise as the reply, which wins part of that back without changing the reply: on a code prompt at temperature 1.0,
   its author measured acceptance going from 60% to 66% (see [api.md](api.md#request-fields)).

2. **Catch repeats in the harness.** Compare each call with the earlier ones in the same answer: the tool and its
   arguments (case and spacing aside), and its result. A call whose arguments and result both match an earlier one
   is a repeat. Give the model a short line instead of the result again, such as "This call repeats one you already
   made, and its result is the same as before. Use that result, try something different, or answer." After three
   repeats, end tool use for that answer and ask for the answer. Comparing results as well keeps legitimate reruns,
   like the tests after an edit, from counting.

3. **Word the last request plainly.** When the limits are reached, say that nothing else will run and ask for what it
   found and what it didn't find or finish, not for the next step. Keep the tools offered in that request: taking them
   away, or sending `tool_choice: "none"`, changes the prompt near its start, and the whole conversation is read again
   ([api.md](api.md#keeping-the-prompt-cache)).

## Settings for daily use

The shipped `serve.conf` is for a first start and for benchmarks. For agents, add
[`serve.agents.conf`](../tools/dsv41-hip/serve.agents.conf) to the end of your `my.conf`, the same on both boxes, and
restart the pair ([the commands](GETTING-STARTED.md#serve)). The last line for a key wins, so nothing further up needs
to change. It sets:

- **Sampling** for a request that sends none: `TEMPERATURE=1.0` with `TOP_K_MAX=56` and a fresh seed. DeepSeek's
  [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) recommends temperature 1.0 and at least 256K
  output tokens, hence `MAX_TOKENS=262144`, which is cut to what `CONTEXT` leaves after the prompt.
- **Thinking on** (`THINKING=1`). A request turns it off with `reasoning_effort: "none"`. `DRAFT_TEMPERATURE=0.9` makes
  sampled thinking a little faster and leaves the text as it is.
- **Four chats at once** that share a pool, a prompt cache, and short requests that go ahead of a long prompt
  (`FILL_CUT_IN`, `FILL_ROUNDS_AUTO`).

`CONTEXT` and `POOL` fit the inputs that Getting started prepares: 65,487 tokens a chat. Agents soon need more, and that
takes inputs with longer RoPE tables: [Longer context](GETTING-STARTED.md#longer-context). If you set a `POOL` below
`STREAMS` x `CONTEXT`, a request without `max_tokens` can hold the rest of the pool while it runs, so set a smaller
`MAX_TOKENS` if other chats have to wait.

## Long thinking

Thinking is off in the shipped configuration (`THINKING=0` in
[`tools/dsv41-hip/serve.conf`](../tools/dsv41-hip/serve.conf)) and on in `serve.agents.conf`. With it on, a separate
loop can show up in very long reasoning (over about 25K tokens of thinking): the model repeats the same stretch of
tokens inside its thinking.

serve.conf turns on the server's `--loop-guard` (`LOOP_GUARD=1`, the default; `0` turns it off). It watches the thinking
for one exact cycle of up to 64 tokens repeated for 256 tokens, then closes the thinking, and the reply goes on. The
same check catches thinking that repeats one short line exactly for that long, such as identical table rows. The details
are in [api.md](api.md#reasoning).

The guard does not catch a longer cycle, such as a whole paragraph written again and again, or a repeat that changes a
few words each time. Sampling is what helps there: use temperature 1.0 for thinking. In replays of one user's agent
turns ([#39](https://github.com/Shoestring-dev/StrixFold/issues/39)), greedy looped in 4 of 4 and temperature 1.0 closed
its thinking by itself in 10 of 10. The same user found no gain from 0.6 on turns that tend to loop.
