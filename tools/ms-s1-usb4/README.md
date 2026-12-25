# ms-s1-usb4: the USB4 host-to-host setting on a pair of Minisforum MS-S1 MAX

Optional and advanced. AMD's "USB4 H2H Enhancement" lifts one TCP stream from about 11.5 to about 29 Gb/s on each cable
between the **front** USB4 ports (AMD) of two MS-S1 MAX. This is the [m5-usb4](../m5-usb4/README.md) module, unchanged,
with a script and a service for this box. The rear USB4 v2 ports are on an Intel controller: the setting and the resets do
not reach it, but the script unloads the USB4 driver for all ports, so anything on the rear ones drops too.

**The risk.** The module sends a message to the chip's system management unit (SMU), and a wrong one can hang the box
until a power cycle. AMD ships the setting off. Measured on one pair with BIOS 1.13 and Linux 7.2.7. The module has two
fixed router numbers, and on another BIOS they may differ. No command here can check that beforehand: `test` only shows
that the SMU answers. So the script refuses any BIOS but 1.13. To be the first on another one, accepting that the box
may hang, put `MS_S1_USB4_ANY_BIOS=1` before the command, as in `sudo MS_S1_USB4_ANY_BIOS=1 ms-s1-usb4 test`.

## What it gave

Two MS-S1 MAX, two cables front to front, both at Gen 3 (20 Gb/s per lane) before and after, MTU 1500:

| TCP, one stream a cable | Off | On |
|---|---:|---:|
| One cable | 11.4 to 11.8 Gb/s | 28.7 to 29.2 Gb/s |
| Both cables | 22.9 to 23.5 Gb/s | 57.8 to 58.1 Gb/s |

StrixFold with DeepSeek-V4.1-Flash-1214, the same build and settings, started in the order off, on, on, off. The
replies were the same in all four:

| | Off | On | Change |
|---|---:|---:|---:|
| Short chat | 80.0 tok/s | 82.4 tok/s | +3.0% |
| One chat at 278K tokens | 53.9 tok/s | 55.3 tok/s | +2.5% |
| Three chats at 278K tokens | 82.9 tok/s | 83.8 tok/s | +1.1%, inside the spread |
| One chat at 278K beside three short ones | 108.4 tok/s | 109.1 tok/s | +0.6%, inside the spread |
| Reading a 278K prompt | 201.8 s | 193.8 s | 4% less time, one run each |

In one of the two starts with the setting, the interfaces' RX missed counter rose by 0.06 to 0.1% of packets, which TCP
sends again.

## Build

Everything below runs on **both** boxes. The module belongs to one kernel version: after a kernel update, build it,
pin it and install it again. Until then the service fails, the box starts normally and the cables run at the old speed.

```bash
sudo apt install build-essential linux-headers-$(uname -r)
cd tools/m5-usb4
make -C /lib/modules/$(uname -r)/build M=$PWD modules
```

If a box cannot install its kernel's headers (ours could not, for a mainline kernel), build on another Linux machine
from the headers of exactly that kernel version, with their folder after `-C`, and copy `bos_usb4h2h.ko` over.

With Secure Boot on, sign the module too: [m5-usb4, Build and sign](../m5-usb4/README.md#build-and-sign). We measured
with Secure Boot off.

## Install

Pin the module's SHA-256 in the script, then install the three files root-owned:

```bash
cd ../ms-s1-usb4
sed -i "s/^SHA=.*/SHA=$(sha256sum ../m5-usb4/bos_usb4h2h.ko | cut -d' ' -f1)/" ms-s1-usb4
sudo install -D -o root -g root -m 644 ../m5-usb4/bos_usb4h2h.ko /usr/local/lib/ms-s1-usb4/bos_usb4h2h.ko
sudo install -o root -g root -m 755 ms-s1-usb4 /usr/local/sbin/ms-s1-usb4
sudo install -o root -g root -m 644 ms-s1-usb4.service /etc/systemd/system/ms-s1-usb4.service
sudo systemctl daemon-reload
```

## Use

```bash
sudo ms-s1-usb4 status    # each front cable: interface, partner, speed per lane, lanes
sudo ms-s1-usb4 test      # harmless: only the SMU's test message, "arg0 0x1234 -> 0x1235"
```

Any other answer to `test`: stop here. With the expected one, and the risk above accepted, stop the model on the pair,
connect over Ethernet or Wi-Fi and not over the USB4 cables, and run this on both boxes at about the same time:

```bash
sudo ms-s1-usb4 on
```

Before a link drops, the script checks that no engine runs, that no disk or dock is on any USB4 port, that a box is on the
other end of both front cables (it waits up to 60 s for one) and that the module loads. Then all USB4 links of the box
drop for about 10–20 s. Both interfaces must be up with an address again for 10 s on end within about 100 s, or it reports
an error. So the addresses must come back by themselves, as after a restart: set them up in systemd-networkd or
NetworkManager, not by hand with `ip`. The names `thunderbolt0` and `thunderbolt1` can swap when the driver loads
again, so match each cable's settings to its port (the PCI path in `udevadm info`), not to its name. To check the result, run `iperf3 -s` on one box and
`iperf3 -c <its USB4 address> -t 8` on the other.

A restart clears the setting. Run it by hand on several days before you automate it: if it ever hangs a box, the
service would hang it again at every start. Then, to apply it at every start, enable the service on both boxes and
restart them together:

```bash
sudo systemctl enable ms-s1-usb4.service
```

The model must start after it. The service runs before `network-online.target`. If yours starts from a systemd user
service, add `Before=user@<your user ID>.service` to `[Unit]`, as we do.

## If a box hangs at the start

Switch it off and on. In the GRUB menu press `e`, add `systemd.mask=ms-s1-usb4.service` to the line that begins with
`linux`, and start with Ctrl-X. That start leaves the setting alone; then `sudo systemctl disable ms-s1-usb4.service`.
Check beforehand that you can reach the GRUB menu, with a screen and a keyboard on the box.

## Undo

On both boxes: `sudo systemctl disable ms-s1-usb4.service`, so that it is not applied at the next start. Then restart
them together, or stop the model and run `sudo ms-s1-usb4 off`. To remove the files after that:

```bash
sudo rm /usr/local/sbin/ms-s1-usb4 /etc/systemd/system/ms-s1-usb4.service
sudo rm -r /usr/local/lib/ms-s1-usb4
sudo systemctl daemon-reload
```
