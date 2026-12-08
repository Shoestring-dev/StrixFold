# Setting up an Acemagic F9A for StrixFold

The Acemagic F9A has the chip StrixFold needs: an AMD Ryzen AI Max+ 395 with the Radeon 8060S (gfx1151) and 128 GB of
memory. It is a 2 litre box with two USB4 ports, OCuLink, Wi-Fi 7 and two M.2 slots. This page covers what is specific
to it: the BIOS items, the boot path, the wireless, and the speed measured with it in a pair.

A user set up an F9A in December 2026, paired it with a Bosgame M5, and measured the pair. If you measure yours, please
post your numbers (see [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md)).

**You need:** two 40 Gb/s-rated USB4 cables, a monitor and a USB keyboard for the BIOS and the first boot, and an
Ethernet cable or the Wi-Fi details. The rest can be done over SSH.

The operating system route is yours. This pair used Void Linux with the userspace in a container, which is
[VOID-RUNIT.md](VOID-RUNIT.md); the Fedora route is [FEDORA-PODMAN.md](FEDORA-PODMAN.md). Either way, read this page
first for the BIOS and the boot path.

## 1. BIOS

Turn the box on and tap **Del** to open the setup (AMI Aptio). Three items matter and the rest are already right:

- **Dedicated Graphics Memory: `0.5G`.** The kernel gives the GPU its memory instead, and a large BIOS carve is a hard
  failure for the doctor. This is the smallest value.
- **PowerLimit: `Balance Mode`.** The box ships in `Performance Mode`; Balance is what upstream's numbers assume, and
  the pair below was measured at it.
- **Nothing may suspend.** There is no suspend item in this firmware at all, so this is satisfied by absence. On a
  systemd distribution, mask `sleep.target` anyway.

As found on the box, already correct: IOMMU `Enabled`, AC Power Lose Control `Power On`, Fast Boot `Disabled`,
Secure Boot `Disabled`. There is no Above 4G Decoding item and no CSM item, because this firmware is UEFI-only and the
box has no discrete GPU. Neither appears in the StrixFold docs.

`Version 2.22.1295` on the status line is the AMI Aptio setup shell, not the platform BIOS. The firmware level is on the
Main tab. Upstream treats firmware level as a precondition for the USB4 link on one brand, so if the link misbehaves
this is the first thing to check.

## 2. Boot

Install the bootloader with `--no-nvram` so no boot entry is written and the build host's boot order cannot change.
Write the EFI fallback path by hand, because GRUB 2.12 has no `--force-extra-removable`:

```bash
grub-install --target=x86_64-efi --efi-directory=/boot --bootloader-id=Void --no-nvram
install -d /boot/EFI/BOOT
cp /boot/EFI/Void/grubx64.efi /boot/EFI/BOOT/BOOTX64.EFI
ls -l /boot/EFI/BOOT/BOOTX64.EFI
```

The box booted from that file with no Boot Override, and the firmware listed it as `NVME:UEFI OS` in the fixed boot order.
If a firmware does not start the disk, Boot Override is the fallback path doing its job.

## 3. The chip and the memory

Two checks decide whether the box is the right one, and both are read off the kernel with no ROCm installed:

```bash
grep gfx_target_version /sys/class/kfd/kfd/topology/nodes/*/properties   # must be 110501
cat /sys/class/drm/card*/device/mem_info_gtt_total                      # must be 133143986176
```

`110501` is `gfx1151`. Node 0 is the CPU and reads `0`, which is normal. If it does not read `110501`, the box is not
the chip the project supports and you stop there rather than at the GPU tests.

`133143986176` is exactly 124 GiB. If it is lower, the kernel command line did not take: one fix and a reboot.

`board_name` reads `Default string`, not `AXB35-02`. That is how the M5-only pieces stay off: the fan boost module and
AMD's USB4 host-to-host SMU setting cannot run on the F9A at all.

## 4. The wireless

The F9A's wireless is a MediaTek MT7925 (`[14c3:7925]`, Filogic 360), the same family as the M5's RZ717, with the same
driver and firmware. It works, with two things to know.

**The AP must allow PMF, and the config must say so.** Against a WPA3-SAE-only access point with PMF enforced,
`ieee80211w=2` is required. Without that line wpa_supplicant discards the AP's RSN IE and sits in `SCANNING` forever
with no error at all:

```
network={
    ssid="Your network"
    key_mgmt=SAE
    sae_password="..."
    ieee80211w=2
}
```

The SSID is case-sensitive, and a lowercase guess fails in the same silent way.

**`options mt7925e disable_aspm=1` in `/etc/modprobe.d`** is worth staging for stability. It takes effect at the next
reboot; do not apply it with `rmmod` while Wi-Fi is the only path to the box.

Both Ethernet ports report `NO-CARRIER` until a cable is in, so Wi-Fi is the only route in before the USB4 cables land.

## 5. Speed on an F9A paired with a Bosgame M5

An F9A and a Bosgame M5 linked by two USB4 cables, DeepSeek V4.1 Flash (the 2.9-bit EXL3 pack), first light's prompts
(`first_light.sh`: a code and a prose reply, then a 1,844-token prompt), drafting on, at the stock power mode. The
Ryzen AI Halo row is the same test on the boxes StrixFold was measured on.

| Pair | Code | Prose | Prompt reading |
|---|---:|---:|---:|
| F9A + Bosgame M5, links at Gen 2 | 69.8 tok/s | 40.9 tok/s | 1,282 tok/s |
| Ryzen AI Halo | 74.5 tok/s | 42.4 tok/s | 1,381 tok/s |

Decode is the median of three runs. Prompt reading is cold: a unique prompt per run, so no kept state can resume, three
runs, median. Longer prompts read faster: 1,423 tok/s at 5,839 tokens and 1,462 at 11,637, against the published pair's
1,543 at 11,594. Two independent runs agreed within 1% on decode and within 6% on prompt reading at the short length,
2% at the long ones. Both cables at once carried 19.28 Gb/s with `iperf3`, 9.64 per cable, RTT 0.7 ms.

**The links train at Gen 2, and that is the firmware, not the cable.** Every link reports 10 Gb/s per lane, which is
what upstream documents for the M5 with this BIOS family: one end of each link never offers Gen 3. Upstream also
measured that Gen 3 alone moves no extra data; the gain comes from AMD's host-to-host setting, which is the M5-only
`tools/m5-usb4` module and is worth 1 to 2% of decode. Not worth chasing on this box.

**Power is the limit, not the link.** The F9A ships in its Performance power mode; set Balance as in section 1. The DMI
string `STXP10_F11_23_V02_IEC0010_BI0020_ACE_120W` is Acemagic's firmware filename, not a power limit, and neither box
exposes `power1_cap`, only `power1_input`, so the cap is not readable from sysfs. Both boxes at Balance is what
upstream's numbers assume.

## 6. What to watch

- **The USB4 ports.** Both are AMD. Upstream records a Framework Desktop and an MS-S1 Max finding no link between their
  AMD ports and linking only when an AMD port met an Intel one. Test one cable before any expensive stage.
- **The SKU.** Press material shows F9A variants on a Max+ PRO 495 with a Radeon 8065S, which is outside the supported
  set. `gfx_target_version` `110501` is the check.
- **Cooling.** The box is 2 litres. Watch the GPU temperature through a long prompt read, and stop if it throttles.
- **The firmware level.** Read it off the Main tab before blaming a cable for a link that will not come up.

## If something goes wrong

- **`gfx_target_version` is not `110501`:** the box is a different part ([section 3](#3-the-chip-and-the-memory)).
- **`mem_info_gtt_total` is below 124 GiB:** the kernel command line did not take ([section 3](#3-the-chip-and-the-memory)).
- **Wi-Fi sits in `SCANNING`:** `ieee80211w=2` is missing, or the SSID case is wrong ([section 4](#4-the-wireless)).
- **The firmware does not start the disk:** Boot Override, and check `BOOTX64.EFI` landed ([section 2](#2-boot)).
