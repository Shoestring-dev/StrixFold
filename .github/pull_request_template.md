<!-- CONTRIBUTING.md says what we look for. One change per pull request. Delete the parts that don't apply. -->

## What this changes

<!-- What was wrong or missing, and what happens now. Link the issue if there is one. -->

## Effect on the defaults

<!-- "None" if the shipped serve.conf gives the same logits, replies and settings as main. Otherwise what changes, and why. -->

New `serve.conf` keys, and what empty means:

## What I ran

<!-- Docs only: leave this out, but say where each number comes from. -->

- Commit, and the `main` commit I compared with:
- Boxes, link, ROCm and kernel:
- Model pack, and the `serve.conf` keys I changed:
- Host tests (passed / failed / skipped), here and on `main`:
- GPU tests (`run_gpu_tests.sh`):
- Same logits hashes and replies as `main`, drafts off and on:
- Speed before and after, every run:

## What I did not run

<!-- And why. "No RDMA card" is fine. -->

## Checklist

- [ ] One change, rebased on the latest `main`.
- [ ] New settings are off by default and documented in `serve.conf`.
- [ ] A test fails without this change and passes with it, or I say above why there is none.
- [ ] `lean_check.py` counts no more problems than on `main`.
- [ ] No private host names, paths, addresses or keys, and no tool co-author lines.
