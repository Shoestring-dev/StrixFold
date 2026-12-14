#!/usr/bin/env bash
# Entry point installed as ~/strixfold.sh on Andromeda.
set -euo pipefail

controller="$HOME/tfp/prefill-optimization/worktree/tools/dsv41-hip/strixfold-control.sh"
if [[ ! -f $controller ]]; then
  printf 'Branch controller is missing: %s\n' "$controller" >&2
  exit 1
fi

exec bash "$controller" "$@"
