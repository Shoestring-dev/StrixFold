# An NVIDIA card beside node0

This is optional and advanced. One NVIDIA card in or beside node0 (rank 0) takes over most of the work that isn't routed
experts. While writing, that is attention, its index, the mixes, the router, the shared expert and the head. In long
prompts it is attention, the index and the mixes of the first 20 of the 40 layers. This page is how to set it up, and
what to do when it fails. What the two settings do and what they can't run with is in [TUNING.md](TUNING.md#decode-rounds-on-an-nvidia-card).

I measured this with both settings off, then both on, one start each, on an earlier build of my own (not this version):

| | Off | On |
|---|---:|---:|
| Writing in a chat of 278K tokens (mean of 6 requests) | 58.2 tok/s | 76.7 tok/s |
| Reading a new prompt of 30,955 tokens (1 run) | 19.90 s | 15.05 s |
| Reading a new prompt of 278,058 tokens (1 run) | 181.75 s | 137.72 s |

Know this first:

- **Replies are not bit-identical to the iGPUs'.** The two GPUs round differently. A KL check could not tell the card
  from ordinary rounding. With `CARD=0` nothing of the card is used.
- **There is no fallback.** If the card, dock or driver fails, the pair ends. You switch the card off in `serve.conf` on
  both boxes and start again ([section 8](#8-switch-it-off)).
- **One setup is tested,** the one in the next table. Other cards, docks, boxes, packs and RDMA are not.

## 1. What you need

| Part | Tested | Notes |
|---|---|---|
| Boxes | Two Minisforum MS-S1 MAX, Linux 7.2.7, two USB4 cables, TCP | Get the pair serving without the card first |
| Card | RTX 3080 10 GB, driver 595.112.07 | Compute capability 8.6 to 8.9 (RTX 30 and 40) is accepted, anything else is refused at start. Only the driver's first card is used |
| Card memory | 7.7 GiB used | 7,385 MiB for writing and 521 MiB for prompts, with `CONTEXT` 1M, `POOL` 2M and `STREAMS=4`. Smaller values need less; I didn't measure how much |
| Slot adapter | PCIe 4.0 x4 to OCuLink, one port | The MS-S1 MAX slot is half height: you need the low bracket |
| Dock | AOOSTAR AG02, OCuLink | Its power supply must suit your card. Mine drew up to 318 W. One cable for each power plug, no splitters |
| Model | nixlab's 1214 pack (EXL3) | |

**Both nodes need an unlimited memlock limit** for the server, in a container or not. In a systemd service that is
`LimitMEMLOCK=infinity`; `ulimit -l` in the shell or container that starts it must say `unlimited`. With a low limit a
start with `CARD=1` fails, because the memory the GPUs share can't be locked.

Have a monitor and keyboard ready for node0. If it only has Wi-Fi, you won't see a failed boot any other way.

## 2. Before you fit the card: USB4 names

**A card in the slot can renumber the PCI buses behind it, and the USB4 routers with them.** On the MS-S1 MAX, expect the
front routers to move from bus `bf` to `c0`. Anything tied to the old number then stops matching, and the boxes can't
link. Check this before you fit the card:

```bash
grep -r '^Path=' /etc/systemd/network/                         # .link files that name a PCI address
grep -rn '0000:' /etc/udev/rules.d/ /usr/local/sbin/ 2>/dev/null
lspci -D | grep -i usb4                                        # today's addresses, to compare later
```

- In a `.link` file, use a pattern for the bus, such as `Path=pci-0000:[bc][0-9a-f]:00.5`. Check that it matches one
  router only.
- If you use [ms-s1-usb4](../tools/ms-s1-usb4/README.md): the script has both addresses fixed in its `NHIS` line. Change
  them there if they moved.

Keep Linux's own NVIDIA drivers off the card too. I block `nouveau`, `nova_core`, `nova_drm`, `nvidiafb` and `rivafb` in
`/etc/modprobe.d/`.

## 3. Fit the card

1. Stop the pair and power off both boxes.
2. With everything off, fit the adapter, the card, its power plugs and the OCuLink cable. **Never plug or unplug OCuLink
   while anything is on.**
3. In the BIOS, keep the integrated GPU as the primary display. Resizable BAR is on in my box, and the card works that
   way. Another MS-S1 MAX owner reports that an NVIDIA card over OCuLink works
   [only with it off](https://github.com/daimonionnn/multi-gpu-llm-toolkit/blob/main/doc/oculink-amd-dgpu.md). If your
   card isn't found, try the other setting.
4. Switch on the dock first, then both boxes. Never switch the dock off while the box is on.

Then check node0:

```bash
lspci -Dn | grep ' 10de:'                                       # the card is there
cat /sys/bus/pci/devices/CARD_ADDRESS/current_link_width        # 4; the speed shows Gen4 only under load
ip -br link                                                     # both USB4 links are up
ls /dev/kfd                                                     # the iGPU is still there
```

No card? Check the power-on order, reseat the cable with both sides off, then try the other Resizable BAR setting.

Serve once with `CARD=0` before you go on. The pair must work with the card just sitting there.

## 4. The driver

Only node0 needs it:

1. NVIDIA's `nvidia` and `nvidia-uvm` modules, built for the running kernel and loaded at every boot, before the server.
2. `/dev/nvidia0`, `/dev/nvidiactl` and `/dev/nvidia-uvm`, which the user that serves can read and write.
3. `libcuda.so.1` of the same version as the modules. If the loader doesn't find it by name, put its absolute path in
   `CARD_LIB`.

I built the modules by hand, load them at boot with `NVreg_DynamicPowerManagement=0`, and keep the library in a folder of
its own. A normal driver install should give you the same three things, but I haven't tested one.

- **With the USB4 host-to-host service,** load the NVIDIA driver after it. That service resets the USB4 routers.
- **In a container,** pass the three devices and an unlimited memlock limit, and mount the library:
  `--device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-uvm --ulimit memlock=-1:-1`. Node1's container
  needs the memlock limit too. The scripts in `packaging/` don't do this yet.
- **Don't leave `nvidia-smi` running in a loop.** It keeps the driver busy, so it can't be unloaded.

## 5. Build and deploy

On node1, as in [BUILD_AND_RUN.md](../tools/dsv41-hip/BUILD_AND_RUN.md#2-build-node1-from-a-clean-committed-tree), with one
more option. `nvcc` must be 12.0 or later; I used 13.3.

```bash
tools/dsv41-hip/zig_build.sh native-hip -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151 -Dcard-nvcc=/path/to/nvcc
tools/dsv41-hip/zig_build.sh dsv41-cpu            # tf-dsv41-card-cache, into zig-out/dsv41-cpu/bin
```

- To build without `nvcc`, give `-Dcard-fatbins=/absolute/folder` in place of `-Dcard-nvcc`. The step
  `dsv41-card-fatbins` makes that folder on a machine that has `nvcc`, as `zig-out/card-fatbins`.
- `-Dcard-sm=86,89` is the default: code for the RTX 30 and the RTX 40 series.

Deploy the same build to both boxes, as always. It also serves with `CARD=0`.

## 6. Make the weight file

The card reads its weights from one file of about 5.2 GB, made once from **both** rank caches. Node1 has both if you
prepared the inputs there. `B` is your bundle, the `BUNDLE` of your `serve.conf`:

```bash
B=~/models/tf-port/YOUR_BUNDLE
mkdir -p $B/card
zig-out/dsv41-cpu/bin/tf-dsv41-card-cache $B/rank0/rank-cache/rank0of2-*.bin $B/rank1/rank-cache/rank1of2-*.bin $B/card/card2.bin
zig-out/dsv41-cpu/bin/tf-dsv41-card-cache --verify $B/card/card2.bin $B/rank0/rank-cache/rank0of2-*.bin $B/rank1/rank-cache/rank1of2-*.bin
```

Then copy it to the same place on node0, which is where `CARD_WEIGHTS` looks for it. Node1 doesn't need it to serve.

`--verify` with both caches is the only check of every weight. The tool uses no GPU, and `--rate MB_S` slows it down so it can
run beside a serving pair. Make the file again for another model pack or new rank caches. The server refuses a file that
belongs to others.

## 7. First start

1. Start the new build with `CARD=0`. Send a few requests with `temperature` 0 and keep the replies.
2. Set `CARD=1` in `serve.conf` on both boxes and start again. The other `CARD_…` keys have defaults that fit these
   boxes; [serve.conf](../tools/dsv41-hip/serve.conf) explains them.
3. When that works, set `CARD_PREFILL=1` on both and start again.

Rank 0's log then shows these lines, among others. Your numbers will differ:

```
dsv41: card NVIDIA GeForce RTX 3080: 4945 MiB of weights, 1805 of pools and rings, 511 of RoPE tables, 124 of scratch; 9653 MiB free before, 2261 after
dsv41: card: 1000 flag round trips: median 11.5 us, the longest 24.8 us
dsv41: CARD=1: rank 0's decode rounds run with the card, link on port 29652, waits end after 10 s
dsv41: card: prompt chunks: 521 MiB of scratch; 2261 MiB free before, 1739 after
dsv41: CARD_PREFILL=1: rank 0: layers 0 to 19 of prompt chunks of 1024 rows and more run on the card, 173 MiB of host memory, waits end after 10 s
```

Rank 1 logs its own `CARD=1` and `CARD_PREFILL=1` lines. Then check:

- **Replies** are worded differently from step 1. They should still make sense.
- **Speed:** compare the same requests with the card off and on.
- **The card:** `sudo dmesg | grep -E 'NVRM: Xid|fallen off'` prints nothing.
- **The output,** if you want more than a look: the KL check for prompts and for writing.

**Cores.** The link's four threads on each box spin while they work, so each needs a core of its own. The defaults are for
the 16-core chip in these boxes: 2 to 5 for these threads, 6 and 7 for the proxy threads, `0,1,8-17,24-31` for the engine
(`CARD_ENGINE_CPUS`). The SMT siblings 18 to 23 stay idle. In a test of the link alone, cores 2 to 5 were 5 to 12% faster
than two other choices.

## 8. Switch it off

Set `CARD=0` **and** `CARD_PREFILL=0` on both boxes and start again. `CARD_PREFILL=1` is refused with `CARD=0`. Nothing then
looks at the card, so this also works with a dead card, no driver or the dock off.

To take the card out, power off both boxes first, then the dock. The USB4 routers may move back to their old bus
([section 2](#2-before-you-fit-the-card-usb4-names)).

## 9. When something fails

**Before the server starts,** the scripts name what is missing:

| Message | What to do |
|---|---|
| `CARD=1 needs a server built with the card's kernels` | Build with `-Dcard-nvcc` and deploy again |
| `CARD=1 needs the NVIDIA driver's library, which does not load here` | Fix `CARD_LIB`, or mount the library in the container |
| `CARD=1 needs the card's weight file` | Make it (section 6), or fix `CARD_WEIGHTS` |
| `CARD=1 needs /dev/nvidia0, not usable here` (or another device) | Is the dock on and the driver loaded? May this user open it? |
| `… is one of CARD_ENGINE_CPUS`, `… is a proxy thread's core`, `… is another link thread's core`, `… is the bulk worker's core` | Give every link thread its own core |
| `CARD_PORT … is among the transport's ports`, `… holds SERVE_PORT` | Choose another `CARD_PORT`. It takes four ports from there |

Other messages name a setting that can't run with the card ([TUNING.md](TUNING.md#decode-rounds-on-an-nvidia-card)).

**While it loads** (most lines begin `dsv41: the card needs`):

| Message | What to do |
|---|---|
| `kit … is without the card's kernels` | One box has a build made without the card's option. Deploy the same build to both |
| `NVIDIA's driver: … does not open` | Is `libcuda.so.1` whole, and of the modules' version? |
| `an NVIDIA card: the driver sees none` | Check `lspci` and `dmesg` |
| `a card of compute capability 8.6 to 8.9 …, not …` | This card isn't supported (8.6 to 8.9 are accepted) |
| `… MiB free on the card, it has …` | Something else uses the card, or lower `POOL`, `CONTEXT` or `STREAMS` |
| `the weight file …: format version …` | Write the file again with this build's tool |
| `a weight file made from the ranks' caches: …`, or another line about the weight file's source | It belongs to other rank caches: make it again |
| `a sound weight file: …`, or `… checksum is wrong` | The file is damaged: make it again |
| `memory that keeps its bits: …` | Data came back changed from the card. Check cable, seating and power before you trust it |
| `HIP does not register … MiB of host memory …` | Raise the memlock limit on that box |
| `card link refused …`, `did not finish the handshake` | The boxes run different builds or settings, or `CARD_PORT` is blocked |
| `cable …'s … may not run on core …: not pinned` | The container or service isn't allowed that core. The link gets slower |

**While it serves,** a failure ends the pair. These are the lines to look for:

| Message | Meaning |
|---|---|
| `card round N failed: …` | A round while writing |
| `prompt chunk N on the card failed: …` | A chunk of a prompt |
| `… logit … is a NaN or infinite …` | No token was taken from that round |
| `NVIDIA's driver did not come back from … within … ms: the call cannot be cancelled, the rank ends` | A call into the driver hung |
| `an Engram read did not end within 120000 ms: it cannot be cancelled, the rank ends` | A drive stopped answering |

The first two lines go on with who gave up (`host`, `igpu`, `card` or `link`), why, and what it waited for. A part that says
`stopped` only followed another one, so look for the part with another reason: `timeout`, `driver`, `peer` (the other box
closed the link), `mismatch`, `data` or `closed`. Then look at the other box's log, and at `dmesg` on node0 for `Xid`.

A timeout at `engram` (writing), `eg0` or `eg1` (prompts, node0's and node1's rows) points at a slow drive. While writing,
node1 reads these rows for both boxes.

## 10. Limits

- **How long a failure takes.** Waits between the devices end after `COLL_GPU_WAIT_S`, 10 seconds by default. A call into
  NVIDIA's driver that never returns ends the process after about 2.25 times that. During the start this limit is ten
  minutes longer.
- **A slow drive ends the pair.** With `CARD_PREFILL=1`, a prompt chunk's Engram rows, up to 200 MB a layer, must arrive
  within `COLL_GPU_WAIT_S`. That is about 20 MB/s at 10 seconds. If your drive can be slower, raise the limit on both
  boxes; every other failure then takes longer to show too.
- **What an exit can't cover.** Nobody can end a process that is stuck in a read inside the kernel. It stays until the read
  ends, but it closes its connection first, so the other box notices. Submitting a read can itself block without a limit.
  The limit on an iGPU wait only works if AMD's driver still answers. If a rank won't go away, reboot that box.
- **Not tested on a serving pair:** pulling the dock's cable or power, and images with the card on.

## 11. After a kernel or driver update

Until the driver fits the new kernel, serve with the card switched off (section 8).

1. Build the NVIDIA modules again for the new kernel, and load them.
2. If you use them, rebuild the USB4 host-to-host module and any changed `thunderbolt_net` module. They are tied to the
   kernel too.
3. Check both USB4 links, then switch the card on again.

After a driver update, `libcuda.so.1` must be of the same version as the modules.

## 12. Common questions

- **An RTX 3090, 4090 or 5070?** The first two should start, but nobody has tried one on a pair. A 5070 is refused. At my
  settings I expect 8 GB to be too little.
- **One box only, or a card in each box?** No. `CARD=1` needs two boxes, and only node0 uses a card.
- **An AMD card?** Not with this code: the kernels are CUDA.
- **A USB4 or Thunderbolt dock?** Not tested. Writing needs very fast round trips to the card.
- **Does it free memory on the boxes?** No. They keep all their weights, so they can run without the card.
- **Power?** My card drew about 285 W while writing, on top of the boxes' usual draw, by its own sensor.
