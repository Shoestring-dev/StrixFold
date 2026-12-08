# Installing Void Linux on a second box, from the first

This is the install procedure used for the second box of a pair: Void Linux, LUKS2 with a passphrase and two FIDO2
keys, LVM, and a pinned kernel, built from the first box with the target disk in a USB enclosure. It is the only part of
the setup that can destroy data, so it is written out step by step, with a check after every step and a stop condition
for every check.

Like [VOID-RUNIT.md](VOID-RUNIT.md), this route is not maintained upstream. It is a worked example, not a supported
platform.

The alternative is a Void live ISO on the target box. This route exists because it needs no monitor, no keyboard and no
second install medium, and because the target's firmware never has to be touched: `--no-nvram` leaves the build host's
boot order alone.

Read [VOID-RUNIT.md](VOID-RUNIT.md) alongside this page. It explains why several steps look the way they do, and it is
where the host configuration after first boot lives.

**What this gives you:** an encrypted target that opens on a FIDO2 touch with no passphrase and no PIN, a pinned kernel,
a bootloader and initramfs proven before the drive leaves the build host, and a header backup on a third machine.

**What it does not give you:** the container, the weights, or the pair. Those are [VOID-RUNIT.md](VOID-RUNIT.md) and
[GETTING-STARTED.md](GETTING-STARTED.md).

## Before you start

- The target disk in a USB enclosure on the build host, and both FIDO2 keys.
- `xtools`, `cryptsetup`, `lvm2`, `gptfdisk`, `dosfstools`, `xfsprogs`, `e2fsprogs`, `parted` on the build host.
- The clevis FIDO2 pin on the build host, at `/usr/bin/clevis-encrypt-fido2` and `/usr/bin/clevis-decrypt-fido2`.
- The kernel package you will pin, in `/var/cache/xbps`, matching the build host's own version.
- A third machine to hold the header backup.

## Step 0, guards before anything is written

Every later step takes `$TGT` as the target disk, and nothing may assume it.

```bash
TGT=/dev/sdX        # from lsblk, filled in at run time, /dev/ prefix included
```

All six must pass, or you stop:

1. **It is on USB.** `readlink -f /sys/block/sdX/device` must contain `usb`. An internal NVMe never does. This is the
   check that stops the build wiping the build host.
2. **It is not the internal disk.** The same path must not resolve under `nvme0`, and `$TGT` must not be `nvme0n1`.
3. **Nothing on it is mounted.** `lsblk -no MOUNTPOINTS $TGT` must be entirely blank.
4. **It is not part of anything.** `pvs $TGT*`, `mdadm --examine`, `blkid $TGT*`: no LVM member, no RAID member. A drive
   that already has Windows on it is expected and fine; a drive in use right now is not.
5. **Size is what you think.** `lsblk -dn -o SIZE $TGT`, matched against the drive you believe is in the target.
6. **The enclosure is stable.** Record `$TGT`, the `/dev/disk/by-id` name and the serial. If the by-id name ever
   disagrees with `$TGT`, stop.

After step 1 every partition is referenced by a device path captured from `lsblk`, never by string concatenation on
`$TGT`. The `p` separator exists for `nvme0n1p2` and `mmcblk0p1` because the base name ends in a digit, and does not
exist for a SCSI or USB disk, where the partitions are `sdb1` and `sdb2`. The enclosure presents as `sdX`, so
`${TGT}p1` names a device that does not exist.

Re-check items 1, 2 and 3 immediately before `partprobe`, `sgdisk`, `mkfs`, `luksFormat`, `pvcreate`, `mount`,
`xbps-install -r`, `grub-install` and every `dd`.

**Stop condition:** any guard fails, or the device name changed since step 0.

## Step 1, tools, and a baseline to compare against

```bash
sudo xbps-install -Sy xtools cryptsetup e2fsprogs xfsprogs dosfstools lvm2 gptfdisk parted
sudo mkdir -p /tmp/chroot-pkgs /tmp/staging
efibootmgr > /tmp/efibootmgr-before.txt        # the proof, later, that nothing changed
ls -l /usr/bin/clevis-encrypt-fido2            # must exist; step 3 needs it on the host
```

`xtools` gives `xchroot` and `xgenfstab`, and Void's own FDE guide uses `xchroot` too.

`/tmp/staging` holds the two files the target needs and nothing produces: `sudoers-<user>` (one line,
`<user> ALL=(ALL:ALL) ALL`) and `usb4-link.run` (the script in step 11). Write both with a file tool, not a shell heredoc.
If either is missing, step 8 and step 11 stop rather than installing a broken file.

## Step 2, partition

```bash
sudo sgdisk --zap-all "$TGT"          # alone, and check it printed "GPT data structures destroyed!"
sudo sgdisk --print "$TGT" | head -8  # must show an empty table and a NEW disk GUID

sudo sgdisk -n 1:2048:+512M -t 1:ef00 -c 1:esp "$TGT"
sudo sgdisk -n 2:0:0 -t 2:4100 -c 2:luks "$TGT"
sudo sgdisk -v "$TGT"                  # "No problems found."
sudo sgdisk -p "$TGT"; sudo partprobe "$TGT"; sleep 4; lsblk -nro NAME,SIZE,LABEL "$TGT"

# capture the real partition paths by PARTLABEL, never by position
P1=$(sudo lsblk -nro NAME,PARTLABEL "$TGT" | awk '$2=="esp"{print "/dev/"$1}')
P2=$(sudo lsblk -nro NAME,PARTLABEL "$TGT" | awk '$2=="luks"{print "/dev/"$1}')
[ -b "$P1" ] && [ -b "$P2" ] || { echo "stop: no esp/luks nodes by label"; exit 1; }
echo "P1=$P1  P2=$P2"

sudo mkfs.vfat -F32 "$P1"      # the ESP is unformatted until this runs
ESP_UUID=$(sudo blkid -s UUID -o value "$P1")
[ -n "$ESP_UUID" ] || { echo "stop: empty ESP uuid"; exit 1; }
```

Three things that were wrong in the first draft, all found by running this step:

- `--clear --mbr-to-gpt` do not belong with `--zap-all`. With them combined, `sgdisk` left the old Windows table in
  place and then refused to create a partition that overlapped it. Run `--zap-all` by itself and confirm the GUID
  changed before creating anything.
- Partition 1 needs an explicit `2048` start. `-n 1:0:+512M` takes its default from the header's first usable sector,
  which `sgdisk` reported as 34 on the disk used here, inside the reserved area.
- The capture must be by `PARTLABEL`. A draft that used `head -1` and `tail -1` and only checked that the two nodes were
  real and different happily passed on leftover Windows partitions when `sgdisk` failed for lack of root, and `$P2`
  pointed at somebody's recovery partition.

`mkfs.vfat` is easy to forget, and without it step 5 mounts an ESP that does not exist and `blkid` returns an empty UUID.

From here on, `$P1` and `$P2` are the only partition names used anywhere. If the enclosure re-enumerates they are stale
in a way that is obvious, rather than stale in a way that writes to somebody else's disk.

## Step 3, LUKS2, and the two FIDO2 keys

Use plain defaults rather than flags that might drift:

```bash
sudo cryptsetup luksFormat --type luks2 "$P2"          # you type the fallback passphrase
sudo cryptsetup luksOpen --type luks2 "$P2" voidnode
LUKS_UUID=$(blkid -o value -s UUID "$P2")              # needed three more times
```

**You type the passphrase**, at a terminal, over `ssh -t`. A weak passphrase makes the keys decoration: slot 0 is
brute-forceable offline with no rate limiting.

Then the plugin, from a pinned revision. Void's `clevis` does not ship this pin, and step 3 needs it on the host,
because that is where the keys get bound to a closed volume:

```bash
sudo xbps-install -Sy clevis libfido2 git
git clone https://github.com/olastor/clevis-pin-fido2 /tmp/clevis-pin-fido2
git -C /tmp/clevis-pin-fido2 checkout d9addbf09756af3f36f06a8f8e900fe0ac81d90e
grep -nE 'curl|wget|nc |bash <' /tmp/clevis-pin-fido2/clevis-{encrypt,decrypt}-fido2   # expect no output
```

That grep is worth honouring: these scripts run as root inside the initramfs on every boot, from a small experimental
repo.

Bind both keys, unpinned, `up: true`:

```bash
fido2-token -L
fido2-token -I /dev/hidrawN | grep hmac-secret      # expect: credProtect, hmac-secret
sudo clevis luks bind -d "$P2" fido2 '{"up": true}'        # key one, touch it
sudo clevis luks bind -d "$P2" fido2 '{"up": true}'        # key two, touch it
sudo clevis luks list -d "$P2"                             # two lines, both "unknown pin 'fido2'"
```

Two lines means two bindings; the wording is cosmetic. Do not record the `hidraw` number: bindings are deliberately
unpinned because boot-time enumeration will not match this one.

Keep one key with each machine and the spare somewhere else entirely. Two keys in the same bag as the box turns two
factors into one.

## Step 4, LVM and filesystems

```bash
sudo pvcreate /dev/mapper/voidnode
sudo vgcreate voidnode /dev/mapper/voidnode
sudo lvcreate -L 50G  -n root voidnode
sudo lvcreate -L 8G   -n swap voidnode
sudo lvcreate -l 100%FREE -n home voidnode
sudo mkfs.xfs -L root /dev/voidnode/root
sudo mkfs.xfs -L home /dev/voidnode/home
sudo mkswap /dev/voidnode/swap
```

`vgcreate voidnode` is the collision guard. If it says the volume group exists, stop: something on this machine already
owns that name. Root is 50 GB; the weights and the cache live on `/home`.

## Step 5, base system, from the host, into the target

```bash
sudo mkdir -p /mnt/build/var/db/xbps/keys
sudo cp -a /var/db/xbps/keys/. /mnt/build/var/db/xbps/keys/
sudo mount /dev/voidnode/root /mnt/build
mountpoint -q /mnt/build || { echo "stop: root did not mount"; exit 1; }
sudo mkdir -p /mnt/build/home /mnt/build/boot
sudo mount /dev/voidnode/home /mnt/build/home
mountpoint -q /mnt/build/home || { echo "stop: home did not mount"; exit 1; }
sudo mount UUID="$ESP_UUID" /mnt/build/boot
mountpoint -q /mnt/build/boot || { echo "stop: ESP did not mount"; exit 1; }
sudo xbps-install -y -Sy -R https://repo-default.voidlinux.org/current -r /mnt/build \
  base-system lvm2 cryptsetup grub-x86_64-efi
sudo du -xsh /mnt/build          # must be gigabytes, not a few megabytes
```

Check the mounts before installing and the size after. The first run failed at the repository key import on a transient
network error, and because nothing verified the mounts it wrote 2.2 MB of skeleton into `/mnt/build` on the build host's
own root filesystem. `xbps-install -r` is happy to install into a directory that is not a mount point.

The ESP is mounted by the UUID captured at step 2, never by a device name.

Then the kernel, pinned to the build host's exact version, before anything can pull a different one:

```bash
sudo cp /var/cache/xbps/linux7.3-7.3.5_1.x86_64.xbps /tmp/chroot-pkgs/
sudo cp /var/cache/xbps/linux7.3-7.3.5_1.x86_64.xbps.sig2 /tmp/chroot-pkgs/
sudo cp /var/cache/xbps/linux7.3-headers-7.3.5_1.x86_64.xbps{,.sig2} /tmp/chroot-pkgs/

# a directory is not a repository until it has an index; xbps-rindex writes <arch>-repodata
sudo xbps-rindex -o /tmp/chroot-pkgs -a /tmp/chroot-pkgs/*.xbps

# point the target at nothing else, or the online repo wins on version
printf '%s\n' "repository=/tmp/chroot-pkgs" | sudo tee /mnt/build/etc/xbps.d/00-repository-main.conf
sudo rm -f /mnt/build/var/cache/xbps/linux7.3*      # the chroot cache holds the newer build
sudo xbps-install -y -f -r /mnt/build linux7.3 linux7.3-headers
sudo rm -f /mnt/build/etc/xbps.d/00-repository-main.conf

sudo ls /mnt/build/boot /mnt/build/lib/modules      # must show 7.3.5_1 and no other 7.3.x
```

Four separate things were wrong with the first draft of this, all found by running it:

- `-R /tmp/chroot-pkgs` adds a repository, it does not restrict to one. The online repo stayed enabled, had a newer
  kernel, and the target got a different version. The override has to go in the target's
  `/etc/xbps.d/00-repository-main.conf`, which does work: with it in place xbps reported the package missing rather than
  quietly using the network.
- A plain directory of `.xbps` files is not a repository. It needs an index, and Void's is `<arch>-repodata` written by
  `xbps-rindex -o <dir> -a <pkgs>`, not `repodata.json`.
- `xbps-install` does not accept a `.xbps` file path as an argument; it resolves everything through the repository pool.
- Force-installing a lower version over a higher one leaves the old kernel's files behind as orphans. That matters more
  than disk space, because `grub-mkconfig` globs `/boot/vmlinuz-*` and sorts by version, so the orphan takes the default
  entry and the box boots a kernel that is not installed.

`base-system` depends on the `linux` metapackage, so Void's default kernel cannot be removed without breaking that
dependency. It is left installed, and the default entry still resolves to the pinned version because it sorts higher.

The target's package database is a single `pkgdb-0.38.plist`, not per-package `.META` files, and `xbps-query` on this
version takes neither `-D` nor a usable `-r` for a chroot. Read it with
`grep -aoE "linux[0-9.]*-[0-9][0-9.]*_[0-9]+" /mnt/build/var/db/xbps/pkgdb-0.38.plist` instead of guessing flags.

`fstab` comes from the host shell, not from inside the chroot:

```bash
sudo xgenfstab /mnt/build | sudo tee /mnt/build/etc/fstab
grep -c . /mnt/build/etc/fstab                            # 4 or more
```

Check that `/`, `/home`, `/boot` and swap all appear, and that the mapper paths say `voidnode`.

Do not trust `xgenfstab` on this layout. Run against the drive here it emitted every line twice, wrote `/boot` by device name,
and omitted swap entirely. The device name is the dangerous one: on the target that disk is internal NVMe and will be
`nvme0n1p1`, so an fstab naming `/dev/sda1` is a boot failure waiting for a reboot. Write the file explicitly with the
ESP UUID and the swap LV, which is four lines and has no opinions.

## Step 6, into the chroot, and it stays entered for steps 7 to 11

```bash
sudo xchroot /mnt/build
```

If `xchroot` is refused, bind the four paths by hand (`/proc`, `/sys`, `/dev`, `/run`) and `chroot /mnt/build`.

## Step 7, packages

```bash
xbps-install -y -Sy >/dev/null 2>&1     # refresh the index once
for p in dracut clevis libfido2 linux-firmware linux-firmware-amd linux-firmware-network \
         openssh dhcpcd tailscale podman crun elogind dbus catatonit \
         lvm2 cryptsetup xfsprogs git rsync curl wget tar xz python3 sudo vim chrony iperf3; do
  out=$(xbps-install -y "$p" 2>&1)
  case "$out" in
    *"already installed"*) echo "have    $p" ;;
    *"not found"*)         echo "MISSING $p" ;;
    *) echo "install $p" ;;
  esac
done
```

One package at a time, because **xbps aborts the whole transaction if any single name is already installed or does not
exist**. The first pass used one long list, died on `chronyd` (the service name; the package is `chrony`) and installed
nothing at all, silently, and it only surfaced three steps later when `git` was not there.

`catatonit` is not a dependency of Void's `podman` and `--init` fails without it. `iperf3` is here because the link test
needs it.

Then the same plugin, installed into the target rather than the host, because it has to be inside the initramfs:

```bash
git clone https://github.com/olastor/clevis-pin-fido2 /tmp/clevis-pin-fido2
git -C /tmp/clevis-pin-fido2 checkout d9addbf09756af3f36f06a8f8e900fe0ac81d90e
cp /tmp/clevis-pin-fido2/clevis-decrypt-fido2 /tmp/clevis-pin-fido2/clevis-encrypt-fido2 /usr/bin/
chmod +x /usr/bin/clevis-encrypt-fido2 /usr/bin/clevis-decrypt-fido2
cp -r /tmp/clevis-pin-fido2/dracut/* /usr/lib/dracut/
ls /usr/lib/dracut/modules.d/60clevis-pin-fido2/      # module-setup.sh must be here
```

## Step 8, user, groups, and the GPU groups the container demands

```bash
getent group render || groupadd -r render
useradd -m -G wheel,audio,video,render -s /bin/bash <user>
passwd <user>                                          # you type this
visudo -c -f /tmp/staging/sudoers-<user> || exit 1
install -m 0440 /tmp/staging/sudoers-<user> /etc/sudoers.d/<user>
```

`render` is not decoration. `strixfold-ct.sh`'s `spec()` exits 1 unless the session's groups include `render`, and
`/dev/dri/card0` is `root:video` 660.

## Step 9, crypttab, dracut config, and the kernel command line

```bash
echo "voidnode UUID=$LUKS_UUID none luks" > /etc/crypttab
cat > /etc/dracut.conf.d/10-crypt.conf <<'EOF'
install_items+=" /etc/crypttab "
add_dracutmodules+=" clevis clevis-pin-fido2 "
hostonly="no"
EOF
```

`hostonly="no"` is not optional: this initramfs is built on somebody else's hardware, and a host-only image would carry
the build host's driver set and could fail to see the target's own disk.

It is also expensive. A generic image came out at 224 MB, and omitting the `firmware` dracut module did not meaningfully
shrink it, because the size is the whole module set rather than the firmware. Two kernels do not fit a 512 MB ESP: the
first rebuild died with `cp: error writing /boot/initramfs-7.3.5_1.img.tmp: No space left on device`, and the image on
disk was a stale one from before the clevis config existed, which is how a key unlock silently becomes a passphrase
prompt. So keep exactly one kernel installed, pin it with `/etc/xbps.d/ignorepkg`
(`ignorepkg=linux7.3,linux7.3-headers`), and if you want more than one kernel, make the ESP 2 GB at step 2.

Then the command line in `/etc/default/grub`, with the new UUID and VG:

```
GRUB_CMDLINE_LINUX_DEFAULT="rd.luks.uuid=<LUKS-UUID> rd.lvm.vg=voidnode amdgpu.gttsize=126976 ttm.pages_limit=32505856 amd_iommu=on iommu=pt swiotlb=131072"
```

`amdgpu.gttsize` and `ttm.pages_limit` are what give the GPU 124 GiB. Do not set `GRUB_ENABLE_CRYPTODISK`; that flag is
for a GRUB that must decrypt `/boot`, which this layout deliberately avoids.

## Step 10, bootloader, initramfs, and the proof

```bash
grub-install --target=x86_64-efi --efi-directory=/boot --bootloader-id=Void --no-nvram
xbps-reconfigure -fa                       # builds the initramfs; must precede grub-mkconfig
grub-mkconfig -o /boot/grub/grub.cfg

# the EFI fallback path, by hand: GRUB 2.12 has no --force-extra-removable
install -d /boot/EFI/BOOT
cp /boot/EFI/Void/grubx64.efi /boot/EFI/BOOT/BOOTX64.EFI
cp /boot/EFI/Void/grub.cfg /boot/EFI/BOOT/grub.cfg 2>/dev/null || true
ls -l /boot/EFI/BOOT/BOOTX64.EFI
```

`--no-nvram` means no boot entry is written, so the build host's boot order cannot change. `--force-extra-removable`
does not exist in GRUB 2.12 (`grub-install --help | grep -c force-extra-removable` returns 0); `--removable` is a
different thing and does not install the fallback path. So the copy is explicit, and the `ls` proves it landed.

`xbps-reconfigure -fa` runs before `grub-mkconfig`. An initramfs already exists by this point, because installing the
kernel package fires the dracut hook, but it would have been built before the clevis config existed, and `grub-mkconfig`
only emits an `initrd` line for a file that is already there.

Verify, all five, before anything else:

```bash
grep 'menuentry ' /boot/grub/grub.cfg | head -2          # eyeball the exact cmdline GRUB will pass
grep -c initrd /boot/grub/grub.cfg                      # must be at least 1
ls /boot/initramfs-*.img                                # the file the menu names must be there
grep -c "rd.lvm.vg=voidvm" /boot/grub/grub.cfg          # must be 0
lsinitrd /boot/initramfs-*.img | grep -E 'clevis-decrypt-fido2|fido2-assert|jose|libfido2'
```

That last line is the difference between a working key and a silent failure: the module declares twelve required
binaries, and if one is missing dracut drops the whole module while still exiting zero. All four names must appear.

## Step 11, services, and the USB4 half

Enable by symlink, from inside the chroot, and only after the service directory exists:

```bash
for s in sshd dhcpcd tailscaled chronyd dbus elogind; do
  [ -d /etc/sv/$s ] && ln -sfn /etc/sv/$s /etc/runit/runsvdir/default/$s
done
ls -l /etc/runit/runsvdir/default/          # every name must appear, or first boot has no sshd
```

The target ships `/etc/sv/sshd`, `/etc/sv/tailscaled`, `/etc/sv/dhcpcd` and `/etc/sv/chronyd` (the package is `chrony`,
the service is `chronyd`), and `xbps-reconfigure` does not enable anything for you.

**Enable in `/etc/runit/runsvdir/default`, not `/var/service`.** `/var/service` is a symlink to
`../run/runit/runsvdir/current`, which does not exist until runit has booted, so inside a chroot every
`ln -s /var/service/$s` fails and leaves you with no sshd on first boot. This happened here; all six links had to be
redone.

Then the USB4 half, which is [VOID-RUNIT.md section 2](VOID-RUNIT.md#2-the-usb4-links): the module, the addressing
script, the udev rule and the `dhcpcd` exclusion. Write the script into `/etc/sv/usb4-link/run` and enable it the same
way, or run it from `/etc/rc.local` as that page does.

## Step 12, teardown, header backup, and the unlock tests

```bash
exit                                            # out of the chroot; the rest runs on the host
diff <(efibootmgr) /tmp/efibootmgr-before.txt            # must be empty
for f in boot home; do sudo umount /mnt/build/$f; done
sudo umount /mnt/build

# unmounting is NOT sufficient: check who still holds the LV
sudo bash -c 'for p in /proc/[0-9]*; do grep -q voidnode-root $p/mountinfo 2>/dev/null && echo "$(basename $p) $(cat $p/comm)"; done'

sudo lvchange -an voidnode; sudo vgchange -an voidnode; sudo cryptsetup close voidnode
sudo cryptsetup luksHeaderBackup "$P2" --header-backup-file /tmp/luks-header-$(date +%F).img
sha256sum /tmp/luks-header-$(date +%F).img         # record it, then copy the file to the third machine
```

That holder check is not paranoia. The teardown failed with `Logical volume voidnode/root contains a filesystem in use`
while `findmnt` showed nothing mounted anywhere. Two things combined: `/` was `rshared`, so new host mounts propagate
into the mount namespaces of already-running containers, and two `podman` processes leaked by earlier failed rootless
builds were still alive. They held the target's root open from inside their namespaces. Nothing was corrupt, but the
volume could not be closed until they were stopped.

The `efibootmgr` diff is the proof that `--no-nvram` did its job, and it can only run here: the target has no
`efibootmgr`, and the chroot has no efivars.

The backup is taken after the clevis binds. A pre-bind backup restores a header with no key bindings, which is a worse
surprise than the one it protects against.

Then exercise the real decrypt path without rebooting. `clevis luks report` printed nothing at all on this clevis
version, so it is not the proof; the proof is an actual unlock with the key in hand:

```bash
sudo cryptsetup open --test-passphrase "$P2"          # slot 0, you type the passphrase
sudo vgchange -an voidnode; sudo cryptsetup close voidnode
sudo clevis luks unlock -d "$P2" -n voidnode && sudo vgchange -an voidnode && sudo cryptsetup close voidnode
```

Run once per key, with only that key inserted: with both in the machine clevis simply tries them in order, so a success
proves nothing about the second one. The `vgchange -an` is not optional: udev auto-activates the volume group the moment
the crypt device appears, and closing without deactivating it first fails with `Device voidnode is still in use`, which
reads like an unlock failure but is not one.

Both bindings should record `up=true, pin=false, uv=false` with different credential IDs, and the volume should open on a
touch alone with no passphrase and no PIN, even if both keys have a PIN set. The bind asks for a PIN because creating a
FIDO2 credential needs user verification; using it needs only presence. That is why the bind prompts and the boot does
not.

**Do not move the drive until both pass.** A volume that only the passphrase opens is a bug you would otherwise discover
after reassembly.

Handoff checklist, each reported with its output:

1. `luksDump` shows slots 0, 1, 2 and two clevis tokens.
2. `grub.cfg` names the new UUID, never `voidvm`, and has at least one `initrd` line.
3. `lsinitrd` shows `clevis-decrypt-fido2`, `fido2-assert`, `jose`, `libfido2`.
4. `diff` against `/tmp/efibootmgr-before.txt` is empty.
5. The package database shows the pinned kernel and no other.
6. Header backup on the third machine, with its sha256 recorded.

## Step 13, first boot on the target

Drive in, power on, touch a key. If the firmware does not start the disk, pick it under Boot Override.

Then, over Ethernet or the network, check:

```bash
uname -r                                  # the pinned version
cat /sys/class/dmi/id/board_name
grep gfx_target_version /sys/class/kfd/kfd/topology/nodes/*/properties   # 110501, no ROCm needed
cat /sys/class/drm/card*/device/mem_info_gtt_total                      # 133143986176
ls /sys/class/nvme; lsblk -o NAME,SIZE,MOUNTPOINTS
ip -br link
```

`gfx_target_version` is the kernel's own answer and needs no ROCm, which matters because ROCm does not exist on either
box until the container is built. It must read `110501`. If it does not, the box is not the chip the project supports
and you stop there rather than at the GPU tests.

If `mem_info_gtt_total` is not 124 GiB, the grub line did not take: one fix and a reboot.

## Banned outright

- `vgextend`, `pvmove`, `lvremove`, `vgremove`, and any `lvcreate` naming anything in the build host's own volume group.

## Abort and recovery

- **A guard fails at step 0:** nothing has been written, stop and re-check the enclosure.
- **`sgdisk` fails:** nothing is written yet. Re-run `--zap-all` alone and confirm the GUID changed.
- **`xbps-install -r` fails:** check the three mounts before retrying, and clear `/mnt/build` if it is not a mount point.
- **The initramfs rebuild fails on space:** remove the default kernel with `xbps-remove -F --force-revdeps`, then rebuild.
- **The volume will not close at step 12:** run the holder check, stop the processes it names, then close.
- **The box does not boot:** Boot Override, and check `BOOTX64.EFI` landed at step 10.
