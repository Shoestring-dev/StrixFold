#!/usr/bin/env python3
"""long_chat.py: does a long chat's reply answer the latest message? A run per server setting, then compare (#134).

The conversations are issue #134's, seed for seed: each turn adds 14,000 characters of this repository's Zig sources
with a key, and every fifth turn asks for an earlier part's key. A turn is wrong when its reply lacks the wanted key;
as in the issue, a reply that names the wanted key and another one too counts as right.

  python3 tools/dsv41-hip/long_chat.py run http://127.0.0.1:18080 base.jsonl --label base --conf RUN/resolved.json
  python3 tools/dsv41-hip/long_chat.py run http://127.0.0.1:18080 keep.jsonl --label keep --history keep
  (the server started again with DRAFTS=0)
  python3 tools/dsv41-hip/long_chat.py run http://127.0.0.1:18080 nodraft.jsonl --label nodraft --from base.jsonl \\
      --only 7:26 7:31 7:36
  python3 tools/dsv41-hip/long_chat.py compare base.jsonl keep.jsonl nodraft.jsonl

--history: what the prompt holds of the earlier turns' thinking. Every request sends it back as reasoning_content, and
the setting is in the request, so one server start covers all three. drop: nothing is sent, the server's default and
DeepSeek's own rule for a chat without tools. keep: chat_template_kwargs {"drop_thinking": false}, for a server and a
chat template that know it. tools: the first message carries "tools": [{}], which the template never writes out but
which makes it keep all thinking, as in a chat with tools; it needs neither. keep and tools stop if the
server's /tokenize shows the thinking is not in the prompt.
--from FILE: every turn's history holds FILE's replies, not this run's, so two servers get the same prompts, turn by
turn. Without it a run's own replies are its history, and two runs' prompts part at the first differing reply.

Each turn is one line of the output file; the same command again goes on where the file ends. Standard library only.
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
FILLER_REV = "01422f1"  # the issue's
PART = 14000
MAX_PROMPT = 140000  # the issue's: a chat ends after the turn that passes it
# the server settings a run records, by name: those that can change a long prompt's rows, its cache or its drafts
ENV = ["TF_DS_" + k for k in (
    "BUNDLE EDIT MODALITIES POOL STREAMS ROUND_ROWS REPLAY_FLOOR REPLY_STATES GRAPHS GRAPHS_EAGER ATTN_SIDE HC_SIDE "
    "HC_INLINE EXPERTS_FUSED HEAD_ARGMAX HIPBLASLT AUX PREFILL_SPLIT PREFILL_SPLIT_ZIP PREFILL_CHUNK_ROWS "
    "PREFILL_INDEX_ROWS PREFILL_GEMM_BATCH PREFILL_MOE_ATOMIC WINDOW_LOGITS DRAFT_BYPASS_AT FIX_K ENGRAM_AIO "
    "ENGRAM_ROW_CACHE_MIB L2_PREFETCH LOAD_RING PROMPT_DISK_GIB PROMPT_DISK_MIN_TOKENS TEST_FAULT").split()] + [
    "TF_COLL_KIND", "TF_COLL_STAGING", "TF_COLL_BULK", "TF_LANES_FROZEN_TIMING", "TF_TOP_K_MAX", "TF_SEED_RANDOM"]
VALUED = ("--context", "--parallel", "--max-tokens", "--temperature", "--prompt-cache-gib", "--draft-temperature")
BARE = ("--thinking", "--no-thinking", "--loop-guard", "--no-drafts")
BANDS = ((0, 60000, "<60K"), (60000, 100000, "60-100K"), (100000, 1 << 60, ">=100K"))


def filler(repo, rev):
    """The Zig sources at `rev`, ordered ignoring punctuation, as in the issue."""
    tar = subprocess.run(["git", "-C", repo, "archive", rev, "zig/src"], check=True, stdout=subprocess.PIPE).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        texts = {m.name: t.extractfile(m).read().decode() for m in t if m.isfile() and m.name.endswith(".zig")}
    return "".join(texts[f] for f in sorted(texts, key=lambda f: ("".join(c for c in f if c.isalnum()), f)))


def conversation(seed, corpus, turns):
    """[(user message, wanted key, asks for an earlier part)], the issue's for this seed."""
    rng = random.Random(seed)
    keys, out, pos = [], [], rng.randrange(1000000)
    for turn in range(1, turns + 1):
        if turn % 5 == 0:
            j = rng.randrange(1, len(keys) + 1)
            out.append((f"What is the key of part {j}? Reply with the key only.", keys[j - 1], True))
            continue
        keys.append(f"K{rng.randrange(100000, 999999)}")
        text = f"Part {len(keys)} (key={keys[-1]}):\n{corpus[pos:pos + PART]}\nReply with 'ok' and this part's key."
        out.append((text, keys[-1], False))
        pos += PART
    return out


def call(url, body=None, timeout=3600):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"{url}: HTTP {e.code}: {e.read().decode(errors='replace')[:400]}")
    except OSError as e:
        sys.exit(f"{url}: {e}; the same command goes on from here")


def ask(args, model, messages):
    """The reply to `messages`: content, reasoning, finish, and what the server says about it."""
    chat = {"messages": messages, "reasoning_effort": args.effort}
    if args.history != "drop":
        plain = chat
        chat = {**plain, "chat_template_kwargs": {"drop_thinking": False}} if args.history == "keep" else \
            {**plain, "messages": [{**messages[0], "tools": [{}]}, *messages[1:]]}
        if any(m.get("reasoning_content") for m in messages):
            kept, dropped = (call(args.base + "/tokenize", c)["count"] for c in (chat, plain))
            if kept <= dropped:
                sys.exit(f"--history {args.history}: the prompt is {kept} tokens, {dropped} without the setting, so "
                         "this server does not keep the earlier thinking")
    body = {**chat, "model": model, "max_tokens": args.max_tokens, "temperature": args.temperature}
    if args.temperature > 0:
        body.update(seed=args.sample_seed, top_k=20)
    d = call(args.base + "/v1/chat/completions", body)
    m = d["choices"][0]["message"]
    usage, runtime = d.get("usage") or {}, d.get("tensorfold") or {}
    said = {k: runtime[k] for k in ("drafts", "sampling", "reasoning_effort", "token_sha", "loop") if k in runtime}
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
            "finish": d["choices"][0].get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "runtime": said}


def verdict(reply, want, earlier):
    """ok, or how it is wrong: stale (an earlier part's key), empty (no content), other."""
    if want in reply["content"]:
        return "ok"
    if not reply["content"].strip():
        return "empty"
    return "stale" if any(k in reply["content"] for k in earlier) else "other"


def load(path):
    """(settings, {(seed, turn): record}, bytes of whole lines); a last line cut off by a stopped run is left out."""
    with open(path, "rb") as f:
        raw = f.read()
    whole = raw[:raw.rfind(b"\n") + 1]
    lines = [json.loads(line) for line in whole.splitlines()]
    if not lines or "settings" not in lines[0]:
        sys.exit(f"{path} is not a long_chat.py run")
    return lines[0]["settings"], {(r["seed"], r["turn"]): r for r in lines[1:]}, len(whole)


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def plain(value):
    """A setting's value for a file people post: a number, a hash or a word serve.conf uses; anything else is "set"."""
    ok = re.fullmatch(r"-?\d*(\.\d+)?|[0-9a-f]{40}|[0-9a-f]{64}|text|text_image|hip|proxy|host|dma|blit", str(value))
    return str(value) if ok else "set"


def server_settings(path):
    """What a run's resolved.json (rank 0's) says about the server: the settings named in ENV, VALUED and BARE alone."""
    with open(path) as f:
        d = json.load(f)
    env, argv = d.get("env", {}), d.get("argv", [])
    flags = [f"{a} {plain(argv[i + 1])}" if a in VALUED else a for i, a in enumerate(argv)
             if a in BARE or a in VALUED and i + 1 < len(argv)]
    hashes = {"commit": (d.get("deploy") or {}).get("commit"), "config_sha256": d.get("config_sha256"),
              "kit_manifest_sha256": d.get("kit_manifest_sha256")}
    return {**{k: v and plain(v) for k, v in hashes.items()}, "flags": " ".join(flags),
            **{k: plain(env[k]) for k in ENV if k in env}}


def run(args):
    args.base = args.base.rstrip("/")
    corpus = filler(args.repo, args.rev)
    model = args.model or call(args.base + "/v1/models")["data"][0]["id"]
    given = None
    settings = {"label": args.label, "history": args.history, "effort": args.effort,
                "temperature": args.temperature, "sample_seed": args.sample_seed, "max_tokens": args.max_tokens,
                "filler_sha256": hashlib.sha256(corpus.encode()).hexdigest(),
                "from_sha256": file_sha(args.source) if args.source else None,
                "server": server_settings(args.conf) if args.conf else None}
    if args.source:
        other, given, _ = load(args.source)
        if other["filler_sha256"] != settings["filler_sha256"]:
            sys.exit(f"{args.source} was run on other filler text")
    done, size = {}, 0
    if os.path.exists(args.out) and os.path.getsize(args.out):
        old, done, size = load(args.out)
        if old != settings:
            changed = sorted(k for k in settings if old.get(k) != settings[k])
            sys.exit(f"{args.out} was run with other settings ({', '.join(changed)}): give this run its own file")
    only = {tuple(int(x) for x in o.split(":")) for o in args.only}
    wrong = 0
    with open(args.out, "ab") as out:
        out.truncate(size)
        if not size:
            out.write((json.dumps({"settings": settings}) + "\n").encode())
            out.flush()
        for seed in sorted({s for s, _ in only}) if only else args.seeds:
            messages, earlier = [], []
            for turn, (text, want, recall) in enumerate(conversation(seed, corpus, args.turns), 1):
                messages.append({"role": "user", "content": text})
                rec = done.get((seed, turn))
                if rec is None and (not only or (seed, turn) in only):
                    t0 = time.time()
                    rec = {"seed": seed, "turn": turn, "recall": recall, "want": want, **ask(args, model, messages)}
                    rec.update(verdict=verdict(rec, want, earlier), seconds=round(time.time() - t0, 1),
                               history_sha=hashlib.sha256(json.dumps(messages).encode()).hexdigest())
                    out.write((json.dumps(rec) + "\n").encode())
                    out.flush()
                    print(f"seed {seed} turn {turn}: {rec['verdict']}, {rec['prompt_tokens']} prompt tokens, "
                          f"{rec['seconds']} s" + ("" if rec["verdict"] == "ok" else
                                                   f"; want {want}, got {rec['content'][:40]!r}"), flush=True)
                wrong += rec is not None and rec["verdict"] != "ok"
                reply = given.get((seed, turn)) if given is not None else rec
                if reply is None:
                    if given is None or not only or any(s == seed and t > turn for s, t in only):
                        print(f"seed {seed}: no reply to turn {turn} for the history; this chat ends here", flush=True)
                    break
                messages.append({"role": "assistant", "content": reply["content"],
                                 "reasoning_content": reply["reasoning"]})
                if want not in earlier:
                    earlier.append(want)
                if (reply["prompt_tokens"] or 0) > MAX_PROMPT:
                    break
    print(f"{args.out}: {wrong} wrong")


def compare(args):
    runs = [(path, *load(path)[:2]) for path in args.files]
    print(f"{'run':<16}{'history':<9}{'effort':<8}{'wrong/turns':<13}{'stale':<7}{'empty':<7}{'other':<7}"
          + "".join(f"{name:<11}" for _, _, name in BANDS) + "mean reply tokens")
    for path, s, recs in runs:
        rows = list(recs.values())
        bad = [r for r in rows if r["verdict"] != "ok"]
        kinds = [sum(r["verdict"] == k for r in bad) for k in ("stale", "empty", "other")]
        bands = []
        for lo, hi, _ in BANDS:
            band = [r for r in rows if lo <= (r["prompt_tokens"] or 0) < hi]
            bands.append(f"{sum(r['verdict'] != 'ok' for r in band)}/{len(band)}")
        mean = sum(r["completion_tokens"] or 0 for r in rows) / max(len(rows), 1)
        print(f"{s['label'] or path:<16}{s['history']:<9}{s['effort']:<8}{f'{len(bad)}/{len(rows)}':<13}"
              + "".join(f"{k:<7}" for k in kinds) + "".join(f"{b:<11}" for b in bands) + f"{mean:.1f}")
    _, first, base = runs[0]
    for path, s, recs in runs[1:]:
        both = sorted(set(base) & set(recs))
        a = {k for k in both if base[k]["verdict"] != "ok"}
        b = {k for k in both if recs[k]["verdict"] != "ok"}
        name = lambda ks: " ".join(f"{seed}:{turn}" for seed, turn in sorted(ks)) or "none"  # noqa: E731
        same = [k for k in both if base[k]["history_sha"] == recs[k]["history_sha"]]
        alike = sum(base[k]["content"] == recs[k]["content"] for k in same)
        print(f"\n{first['label'] or args.files[0]} against {s['label'] or path}: {len(both)} turns in both, "
              f"{len(same)} with the same messages, {alike} of those with the same reply")
        print(f"  wrong in both: {name(a & b)}\n  only in the first: {name(a - b)}")
        print(f"  only in the second: {name(b - a)}")
        flat = [{**{k: v for k, v in x.items() if k != "server"}, **(x["server"] or {})} for x in (first, s)]
        for k in sorted(set(flat[0]) | set(flat[1])):
            if k != "label" and flat[0].get(k) != flat[1].get(k):
                print(f"  {k}: {flat[0].get(k)} -> {flat[1].get(k)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="one server setting's turns into a file")
    r.add_argument("base")
    r.add_argument("out")
    r.add_argument("--label", default="")
    r.add_argument("--model", help="default: the server's first")
    r.add_argument("--history", choices=("drop", "keep", "tools"), default="drop")
    r.add_argument("--effort", choices=("low", "high", "max"), default="high")
    r.add_argument("--seeds", type=int, nargs="+", default=[7, 0, 11])
    r.add_argument("--turns", type=int, default=39)
    r.add_argument("--only", nargs="+", default=[], metavar="SEED:TURN", help="with --from: these turns alone")
    r.add_argument("--from", dest="source", metavar="FILE", help="take the history's replies from this run")
    r.add_argument("--conf", help="rank 0's resolved.json: a fixed list of its settings goes in the file")
    r.add_argument("--max-tokens", type=int, default=8000)
    r.add_argument("--temperature", type=float, default=0)
    r.add_argument("--sample-seed", type=int, default=1, help="the request seed when --temperature is above 0")
    r.add_argument("--repo", default=os.path.dirname(os.path.dirname(HERE)), help="the checkout the filler is from")
    r.add_argument("--rev", default=FILLER_REV)
    c = sub.add_parser("compare", help="runs side by side; the first against each other one")
    c.add_argument("files", nargs="+")
    args = p.parse_args(argv)
    if args.command == "compare":
        return compare(args)
    if args.only and (not args.source or not all(re.fullmatch(r"\d+:\d+", o) for o in args.only)):
        p.error("--only takes SEED:TURN and needs --from (the turns before it are not run)")
    return run(args)


if __name__ == "__main__":
    main()
