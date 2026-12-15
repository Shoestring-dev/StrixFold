# Matching code on Andromeda and Vivian

Use `~/tfp/prefill-optimization/worktree` on **both** hosts for the
`jmejiaperez` development branch. A verified SCP Git bundle supplies the same
commit/tree without GitHub authentication or a Vivian build. Original checkouts
under `~/tfp/src/TensorFold` remain preserved, including Andromeda's local files
and Vivian's hardware clock fix. That fix is an ancestor of the tested build.

From Andromeda, compare development identities:

```bash
git -C ~/tfp/prefill-optimization/worktree rev-parse HEAD
ssh node0 'git -C ~/tfp/prefill-optimization/worktree rev-parse HEAD'
git -C ~/tfp/prefill-optimization/worktree status --short
ssh node0 'git -C ~/tfp/prefill-optimization/worktree status --short'
```

Both commits must match and both status outputs must be empty. The reproducible
mirror command, run from the clean committed Andromeda branch, is:

```bash
python3 ~/tfp/prefill-optimization/worktree/tools/dsv41-hip/mirror_research_source.py
```

It creates a content-hashed bundle and receipt, verifies the remote SHA256 and
Git commit/tree, and clones a new checkout or performs a normal fast-forward
update. It refuses a dirty/different destination branch or non-fast-forward
history. It never resets, cleans, overwrites local patches or deploys code.

The tested native bundle is independently pinned to
`deploy/dma-adaptive-cadence-v1`, build source
`7c845b73210d63aa71094fb6385dc3afce703ac8`. Newer branch commits contain tools,
documentation and evidence; their `zig` subtree remains identical to that build.
`DEPLOY.json`, `NATIVE-SHA256.json` and `source/SOURCE.json` identify the compiled
native/GPU files and exact committed build source on each host. Both running
ranks use identical native artifacts during every experiment; production
recovery uses the separate captured 6f DMA-on build.

Code mirroring does not restore the missing historical independent numerical
oracle 1067cf0. Split-K arithmetic changes remain unqualified until a suitable
independent reference is established, with existing frozen budgets preserved.

See [optional profiles](DMA-PREFILL-PROFILES.md) for prepared configurations and
explicit operator activation/rollback. Branch synchronization alone does not
restart inference or enable a profile.
