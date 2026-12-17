# Pinned file manifests for DeepSeek-V4.1-Flash-1214 (LibertAI 2.9 bpw)

- `checkpoint_files.json`: every file of LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw at
  1968c029b952217428c9639e68a91e0279e6f138, as published.
- `original_files.json`: every file of deepseek-ai/DeepSeek-V4.1-Flash-1214 at 1589ebaad349c28fa53ee02584ff0b48c1728522
  (a copy of `../nixlab-1214-307f7d7c/original_files.json`, so each lock stays self-contained; prepare/verify
  authenticate only the Engram shards 47/48 from it, and those are byte-identical at the earlier 8108c1f4).

Both written from the Hub's blob metadata (`HfApi().model_info(repo, revision, files_metadata=True)`): an LFS file is
pinned by its sha256, a git file by its blob sha1, in the schema of `assets/checkpoint_files.json`. Used through
`locks/libertai-1214-1968c029.json` (`TFP_INPUT_LOCK` for prepare_inputs.sh / verify_inputs.sh, `--lock` for the Python tools).
