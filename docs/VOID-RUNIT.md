# StrixFold in Podman on Void Linux

This guide runs StrixFold on Void Linux with its userspace in a rootless Podman container: ROCm, Python 3.13 and the
build tools live in the image, and the host keeps only the kernel, its GPU driver, the USB4 links and Podman. The files
are in [packaging/podman/](../packaging/podman/). It is a different route to the same steps as
[GETTING-STARTED.md](GETTING-STARTED.md): sections 1 to 3 below replace its steps 2 and 3, and from step 4 on you follow
GETTING-STARTED inside the container, with the differences in [section 4](#4-getting-started-inside-the-container).

**This route is not maintained upstream.** StrixFold is built for systemd distributions, and the Fedora route is the
documented container path. Void works, and nothing here is hard, but the maintainers will not carry it: treat this page
as a worked example and expect to debug your own box.

## What runit is, and why this page exists

Void ships runit instead of systemd. runit is a supervision suite: PID 1 starts a directory of small shell scripts, one
per service, and a supervisor (`runsv`) restarts each one if it exits. Out of the box there is no unit file format, no
D-Bus control interface, no journal, and no user manager, though each of those has a Void answer: services are
[shell scripts](https://docs.voidlinux.org/config/services/index.html), logging is
[socklog](https://docs.voidlinux.org/config/services/logging.html), per-user services are
[turnstile](https://docs.voidlinux.org/config/services/user-services.html), and sessions are
[elogind](https://docs.voidlinux.org/config/session-management.html).

That last absence is the one that matters most here. systemd's user manager is what gives a logged-in user a delegated
cgroup subtree, and rootless Podman needs that subtree to set `--cpus`, `--memory` or `--cgroup-conf`. On Void the
session cgroup is created by elogind and then left root-owned, so `crun` refuses every limit with
`cannot set limits without cgroups`. Nothing on Void closes that gap: the code that does v2 subtree delegation lives in
systemd, and elogind dropped it.

The other differences are smaller, but each one changes a command you would otherwise type from a systemd guide:

| On a systemd distribution | On Void |
|---|---|
| `systemctl enable x` | `ln -s /etc/sv/x /etc/runit/runsvdir/default/x` |
| `systemd-run --user --scope CMD` | a shim that drops the flags and execs CMD |
| `systemctl mask sleep.target` | nothing to mask; no suspend service exists |
| `loginctl enable-linger` | the same command, from elogind |
| a unit file for a boot hook | `/etc/rc.local`, run by `/etc/runit/2` in stage 2 |
| `journalctl -u x` | the service's own log, or socklog |
| `apt` or `dnf` | `xbps-install`, with its own traps ([section 5](#5-limits-for-builds-and-input-jobs)) |
| `systemctl status x` | `sv status x`, which needs root to read the supervise socket |

Boot runs in three stages. `/etc/runit/1` does the one-time setup, including the scripts in `/etc/runit/core-services/`
that mount filesystems, load modules and apply sysctls. `/etc/runit/2` runs `/etc/rc.local` and then starts the
supervisors. `/etc/runit/3` stops everything.

Everything below is what replaces the systemd pieces, measured on a pair in December 2026.

The pair:

| | node0 | node1 |
|---|---|---|
| Box | Bosgame M5 | Acemagic F9A |
| OS | Void Linux, kernel 7.3.5 | Void Linux, kernel 7.3.5 |
| Podman | 6.1.4 (crun) | 6.1.4 (crun) |

Both have the Ryzen AI Max+ 395 with 128 GB. The image has ROCm 10.1.0 (HIP 7.16, AMD clang 24), newer than the
10.0.0-4 (HIP 7.15) the published numbers use; StrixFold's build, kit and GPU tests pass on it
([Results](#results)). The box-specific parts are in [ACEMAGIC-F9A.md](ACEMAGIC-F9A.md).

## 1. The host, on both boxes

Install Podman and the pieces it needs, put yourself in the GPU's groups, then log out and back in:

```bash
sudo xbps-install -y podman crun catatonit fuse-overlayfs passt slirp4netns netavark elogind dbus
sudo usermod -aG render,video "$USER"
```

`catatonit` is not a dependency of Void's `podman` and `--init` fails without it. `render` is not decoration either:
`strixfold-ct.sh`'s `spec()` exits 1 unless the session's groups include it, and `/dev/dri/card0` is `root:video` 660.

Enable the session pieces and keep the runtime directory alive when the last session closes:

```bash
sudo ln -sfn /etc/sv/dbus /etc/runit/runsvdir/default/dbus
sudo ln -sfn /etc/sv/elogind /etc/runit/runsvdir/default/elogind
loginctl enable-linger "$USER"
```

**Enable services in `/etc/runit/runsvdir/default`, never `/var/service`.** `/var/service` is a symlink to
`../run/runit/runsvdir/current`, which does not exist until runit has booted, so inside a chroot every
`ln -s /var/service/$s` fails with "No such file or directory" and leaves you with no sshd on first boot.

Linger is load-bearing: without it `/run/user/1000` goes away with the last session and a detached build dies with
`lstat /run/user/1000: no such file or directory`.

**Do not edit PAM.** Stock Void already wires logind in: `/etc/pam.d/system-login` ships
`-session optional pam_elogind.so` and `-session optional pam_dumb_runtime_dir.so`, and both the local and remote login
stacks include `system-login`.

Mount `/dev/mqueue` from `/etc/rc.local`, not `fstab`. Void creates no `/dev/mqueue` directory and `fstab` cannot make a
mount point, so an fstab line only produces `mount: /dev/mqueue: mount point does not exist` on every boot:

```bash
sudo tee -a /etc/rc.local >/dev/null <<'EOF'
mkdir -p /dev/mqueue
mount -t mqueue mqueue /dev/mqueue
EOF
```

`/etc/runit/2` runs that file in stage 2 before services start, and it is already `0755` on a stock Void box.

**Leave `/` private, not `rshared`.** Rootless Podman warns `"/" is not a shared mount`, and the warning is harmless
because `spec()` uses plain `-v` binds, which default to private propagation. Making `/` shared is also what pins a
volume at teardown: host mounts propagate into running container namespaces and `findmnt` then reports the volume as
unmounted while the kernel refuses to deactivate it. If a run ever shows missing mounts inside the container, the
answer is `rslave`, not `rshared`.

## 2. The USB4 links

Void loads no `thunderbolt_net`, so the link is alive at the bus with no network interface. Load it at boot:

```bash
echo thunderbolt_net | sudo tee /etc/modules-load.d/thunderbolt.conf
```

**Address by the Thunderbolt router number, never by interface name.** The indices are crossed between two boxes:
`thunderbolt0` is router `0-2` on one and router `1-2` on the other, so index-matched addressing puts each subnet on
opposite ends of different cables. It looks like a dead link with a healthy ARP entry, because Linux answers ARP for
any local address on any interface. The tell is `tx_bytes` climbing while `rx_bytes` never moves.

MAC matching is not stable either: `tb_net` MACs are generated per link and all start `02:`.

Save this as `/usr/local/sbin/strixfold-link-up`, with your own hostnames and addresses in the `case`:

```bash
#!/bin/sh
set -e
case "$(hostname)" in
  node0) A0=10.40.0.1/24; A1=10.40.1.1/24 ;;
  node1) A0=10.40.0.2/24; A1=10.40.1.2/24 ;;
  *) exit 0 ;;
esac
# Linux lets idle USB4 controllers sleep, which loses sight of a restarting partner.
for f in /sys/bus/pci/drivers/thunderbolt/0000:*/power/control \
         /sys/bus/thunderbolt/devices/[0-9]-0/power/control; do
  [ -w "$f" ] && echo on > "$f" || true
done
for n in /sys/class/net/thunderbolt*; do
  [ -e "$n/device" ] || continue
  i=${n##*/}
  tb=$(basename "$(readlink -f "$n/device")")
  case "${tb%%-*}" in
    0) addr=$A0 ;;
    1) addr=$A1 ;;
    *) continue ;;
  esac
  ip link set "$i" mtu 1500
  sysctl -qw "net.ipv6.conf.$i.disable_ipv6=1"
  ip address flush dev "$i" scope global
  ip address add "$addr" dev "$i"
  ip link set "$i" up
done
```

Run it from `/etc/rc.local` and from a udev rule, so a partner that comes back later still gets addressed:

```bash
sudo chmod 755 /usr/local/sbin/strixfold-link-up
echo '/usr/local/sbin/strixfold-link-up' | sudo tee -a /etc/rc.local
sudo mkdir -p /etc/udev/rules.d
echo 'SUBSYSTEM=="net", ACTION=="add", KERNEL=="thunderbolt*", RUN+="/usr/local/sbin/strixfold-link-up"' \
  | sudo tee /etc/udev/rules.d/85-strixfold-link.rules
```

Keep `dhcpcd` off those interfaces, or it probes them and adds `169.254.x` link-local addresses:

```bash
echo 'denyinterfaces thunderbolt*' | sudo tee -a /etc/dhcpcd.conf
```

Then the rest of [FEDORA-PODMAN.md section 2](FEDORA-PODMAN.md#2-the-usb4-links): the ssh key, the container sshd on
`10.40.0.1:2222`, and the `node0` alias.

## 3. The container

Follow [FEDORA-PODMAN.md section 3](FEDORA-PODMAN.md#3-the-container) unchanged. `build`, `create`, `start`, `exec`,
`check` and `sshd` all work rootless on Void.

One thing to add: `/etc/localtime` must exist, because `spec()` binds it. Void does not create it:

```bash
sudo ln -sfn /usr/share/zoneinfo/America/Los_Angeles /etc/localtime
```

## 4. GETTING-STARTED inside the container

Follow [GETTING-STARTED.md](GETTING-STARTED.md) from step 4 inside the container, with these differences.

**Void has no `python3.13` package at all**, and its `python3` is 3.14, which the cp313 lock rejects. Provision the
interpreter with `uv` instead, with `--seed` so upstream's `--require-hashes` line runs verbatim:

```bash
uv python install 3.13 --seed
```

`uv` lands in `~/.local/bin`, which is not on a non-interactive PATH, so use full paths in scripts.

**A `systemd-run` shim at `/usr/local/bin/systemd-run`.** `zig_build.sh` `exec`s `systemd-run` directly and dies with
`exec: systemd-run: not found` without it. The shim drops the scope flags and execs the payload unchanged:

```bash
#!/bin/sh
while [ $# -gt 0 ]; do
  case "$1" in
    -p|--property) shift 2 ;;
    --) shift; break ;;
    -*) shift ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { echo "systemd-run shim: no payload" >&2; exit 2; }
exec "$@"
```

Put it in `/usr/local/bin`, not in a shell rc file. Bash reads no rc file at all for a non-interactive ssh command,
which is exactly how the build scripts run, so an rc-file version works on a zsh box and silently not on a bash one.
Nothing is shadowed, because Void ships no real `systemd-run`.

**`SPAWN_UNIT=0`, as shipped in `serve.conf`.** At 1, `serve_lib.sh` starts each rank and its GPU-lock holder as transient user
units through `systemd-run --user`.

## 5. Limits for builds and input jobs

`strixfold-ct.sh job` sets CPU and memory limits, and a limit needs a delegated cgroup: root, or a systemd user manager.
Void has neither for a normal user, so `crun` refuses every limit with
`crun: cannot set limits without cgroups: create /sys/fs/cgroup/<id>: Permission denied`.

`job` detects that and runs the job uncapped instead of failing, with a line on stderr saying so. `CT_JOB_LIMITS`
overrides the detection: `1` always sets the limits, `0` never does. On a systemd box nothing changes.

If you run a pinned checkout, the detection has to be in the copy you run: `deploy_rank0.sh` refuses any uncommitted
change to a tracked file.

The gap is structural, not a configuration miss. `--cgroup-manager=disabled` is not accepted by Podman 6,
`containers.conf` has no cgroup-parent default, elogind creates the session cgroup but does not delegate it, and the
code that does v2 subtree delegation lives in systemd. Rootful Podman applies limits fine, but with `--userns keep-id`
it writes root-owned files through the input tree.

What this costs: a runaway job is no longer memory-capped. Run one job at a time with the lanes stopped, and the OOM
killer will pick the runaway rather than a stopped engine.

## Results

The pair above, `serve.conf` with `CONTEXT=1048576`, `DRAFTS=1`, thinking off for the bench. Decode is the median of
three runs; prompt reading is cold, a unique prompt per run so no kept state can resume, three runs, median.

| | This pair | Published Ryzen AI Halo pair |
|---|---:|---:|
| `first_light.sh` code / prose | 69.8 / 40.9 tok/s | 74.5 / 42.4 tok/s |
| `first_light.sh` prompt reading, 1,844 tokens | 1,282 tok/s | 1,381 tok/s |
| Prompt reading, 5,839 tokens | 1,423 tok/s | |
| Prompt reading, 11,637 tokens | 1,462 tok/s | 1,543 tok/s at 11,594 |

Cold prefill at the lengths TensorFold's [CONTRIBUTING.md](upstream/CONTRIBUTING.md#performance-receipts) asks for,
with `PROMPT_CACHE_GIB=0` and `PROMPT_DISK_GIB=0` on both boxes, exact token arrays, a unique prompt per run, three
runs, median. `cached_tokens` was 0 on every run.

| Prompt tokens | Cold prefill |
|---|---:|
| 2,048 | 1,239 tok/s |
| 8,192 | 1,429 tok/s |
| 32,768 | 1,480 tok/s |
| 65,536 | 1,473 tok/s |
| 131,072 | 1,439 tok/s |
| 1,048,000 | 1,123 tok/s |

The last row is the served window, 1,048,558 tokens, less one reply token. Reading slows at the top of the window,
which is the bounded replay: the encoder-only chunk stops at the window and the rest is replayed.

The links trained at Gen 2 (10 Gb/s per lane, two lanes each), which is what the M5 firmware does too. Both cables at
once carried 19.28 Gb/s with `iperf3`, 9.64 per cable, RTT 0.7 ms. Host tests passed, the kit built 280 of 280 variants,
and the GPU tests passed. From a cold boot `first_light.sh up` was ready in 35 to 51 s.

## If something goes wrong

- **`crun: cannot set limits without cgroups`:** `CT_JOB_LIMITS=1` forced the limits on a box with no delegated
  cgroup ([section 5](#5-limits-for-builds-and-input-jobs)).
- **`exec: systemd-run: not found`:** the shim is missing or not in `/usr/local/bin`
  ([section 4](#4-getting-started-inside-the-container)).
- **`lstat /run/user/1000: no such file or directory`:** linger is off ([section 1](#1-the-host-on-both-boxes)).
- **`statfs /dev/mqueue: no such file or directory`:** the `rc.local` lines are missing ([section 1](#1-the-host-on-both-boxes)).
- **The link is up but pings go nowhere:** the addresses are on the wrong ends of the cables. Check `tx_bytes` against
  `rx_bytes` per interface and address by router number ([section 2](#2-the-usb4-links)).
- **A volume will not deactivate at teardown:** a leaked `podman` process is holding it. `pgrep -a podman` first.
