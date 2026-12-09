#!/bin/bash
# test_strixfold_ct.sh: the job command's limit decision, without starting a container.
# Fakes podman so its argv is recorded, and id so the render-group gate passes anywhere,
# then checks the flags per CT_JOB_LIMITS.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CT=$HERE/strixfold-ct.sh
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/bin"
cat > "$TMP/bin/podman" <<'EOF'
#!/bin/sh
printf '%s\n' "$@" > "$PODMAN_ARGS"
EOF
cat > "$TMP/bin/id" <<'EOF'
#!/bin/sh
echo "enno render video"
EOF
chmod +x "$TMP/bin/podman" "$TMP/bin/id"

run() {  # run CT_JOB_LIMITS=$1, leaving the argv in $TMP/args and stderr in $TMP/err
  PODMAN_ARGS=$TMP/args PATH=$TMP/bin:$PATH CT_JOB_LIMITS=$1 "$CT" job true 2>"$TMP/err"
}

fail() { echo "FAIL: $*" >&2; exit 1; }

# 0: never limited, and the message names the setting rather than the host.
run 0
grep -qx -- '--cpus' "$TMP/args" && fail "CT_JOB_LIMITS=0 still passed --cpus"
grep -qx -- '--memory' "$TMP/args" && fail "CT_JOB_LIMITS=0 still passed --memory"
grep -q 'CT_JOB_LIMITS=0' "$TMP/err" || fail "CT_JOB_LIMITS=0 did not say why"

# 1: always limited.
run 1
grep -qx -- '--cpus' "$TMP/args" || fail "CT_JOB_LIMITS=1 did not pass --cpus"
grep -qx -- '--memory' "$TMP/args" || fail "CT_JOB_LIMITS=1 did not pass --memory"
grep -qx -- '--cgroup-conf' "$TMP/args" || fail "CT_JOB_LIMITS=1 did not pass --cgroup-conf"

# auto: limited only where the user manager's cgroup delegates a subtree, which is where
# rootless podman creates its scope. The process's own cgroup is not the one that matters.
um=$(systemctl --user show -p ControlGroup --value 2>/dev/null) || um=
run auto
if [ -n "$um" ] && [ -w "/sys/fs/cgroup$um/cgroup.subtree_control" ]; then
  grep -qx -- '--cpus' "$TMP/args" || fail "auto did not limit on a host that delegates a cgroup"
else
  grep -qx -- '--cpus' "$TMP/args" && fail "auto limited without a delegated cgroup"
  grep -q 'no delegated cgroup' "$TMP/err" || fail "auto did not say why"
fi

echo "ok: 3 cases"
