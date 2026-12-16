# Pinned file manifests for DeepSeek-V4.1-Flash-1214 (nixlab 2.91 bpw)

- `checkpoint_files.json`: every file of nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw at 31507125e81c6f4709b224d39955f99691da8576
  (2026-12-15, "2.91bpw"; the Hub's only revision since nixlab rewrote the repository's history that day).
- `original_files.json`: every file of deepseek-ai/DeepSeek-V4.1-Flash-1214 at 1589ebaad349c28fa53ee02584ff0b48c1728522
  (prepare/verify authenticate only the Engram shards 47/48 from it; the same file as `../nixlab-1214-307f7d7c/`'s).

Both written from the Hub's blob metadata (`HfApi().model_info(repo, revision, files_metadata=True)`): an LFS file is
pinned by its sha256, a git file by its blob sha1, in the schema of `assets/checkpoint_files.json`. Used through
`locks/nixlab-1214-31507125.json` (`TFP_INPUT_LOCK` for prepare_inputs.sh / verify_inputs.sh, `--lock` for the Python tools).
