#!/bin/bash
# test_ms_s1_usb4.sh: ms-s1-usb4 refuses, with every link still up, whatever it can check beforehand, and puts the driver
# back when it fails later. Host only: a copy with its paths pointed at a scratch folder and stubs for modprobe, insmod
# and the rest; it touches nothing on this machine. Run: tools/ms-s1-usb4/test_ms_s1_usb4.sh (exit 0 when all pass).
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d) || exit 1
trap 'rm -rf "$tmp"' EXIT
pass=0 fail=0
A=0000:bf:00.5 B=0000:bf:00.6

mkdir -p "$tmp/bin"
stub() { printf '#!/bin/bash\n%s\n' "$2" >"$tmp/bin/$1"; chmod +x "$tmp/bin/$1"; }
# the interfaces and the driver go and come back with the modules
stub modprobe "echo \"modprobe \$*\" >>'$tmp/calls'; m='$tmp/sys/module/thunderbolt'
case \"\$*\" in '-r thunderbolt_net') for n in '$tmp'/sys/bus/pci/devices/*/domain*/*/*/*/net; do mv \"\$n\" \"\$n.off\"; done ;;
'-r thunderbolt') mv \$m \$m.off ;; thunderbolt) [ ! -e \$m.off ] || mv \$m.off \$m ;;
thunderbolt_net) for n in '$tmp'/sys/bus/pci/devices/*/domain*/*/*/*/net.off; do [ ! -e \"\$n\" ] || mv \"\$n\" \"\${n%.off}\"; done ;; esac"
stub rmmod "echo \"rmmod \$*\" >>'$tmp/calls'"
stub insmod "echo \"insmod \$2\" >>'$tmp/calls'; [ ! -e '$tmp/unsigned' ]"
stub stat 'echo root:644'
stub sha256sum 'echo "cafe  $1"'
stub modinfo 'uname -r'
stub id 'echo 0'
stub sleep 'exit 0'
stub flock 'exit 0'
stub pgrep 'exit 1'
stub ip "echo \"\$5\" >>'$tmp/asked'; cat '$tmp/address'"
# the marker the script wrote last, then the chip's answers
stub dmesg "cat '$tmp/kmsg' '$tmp/chip'"

# device ADDRESS DEVICE DOMAIN PARTNER: a router, with the other box and its interface on it when PARTNER is given
device() {
  local d=$tmp/sys/bus/pci/devices/$1 p
  mkdir -p "$d/power" "$d/domain$3/$3-0"
  echo 0x1022 >"$d/vendor"; echo "$2" >"$d/device"; echo "acpi pm" >"$d/reset_method"; echo untouched >"$d/reset"
  echo auto >"$d/power/control"
  [ -n "$4" ] || return 0
  p=$d/domain$3/$3-0/$3-2
  mkdir -p "$p/$3-2.0/net/tb$3"; echo "$4" >"$p/device_name"; echo "20.0 Gb/s" >"$p/rx_speed"; echo 2 >"$p/rx_lanes"
  echo DEVTYPE=thunderbolt_xdomain >"$p/uevent"
  echo up >"$p/$3-2.0/net/tb$3/operstate"; ln -s "$p/$3-2.0" "$p/$3-2.0/net/tb$3/device"
  ln -s "$p" "$tmp/sys/bus/thunderbolt/devices/$3-2"
}

# box BIOS [PARTNER_B]: a fresh fake MS-S1 MAX with both cables in, or the second one empty
box() {
  rm -rf "$tmp/sys" "$tmp/run" "$tmp/engine" "$tmp/unsigned"; : >"$tmp/calls"; : >"$tmp/kmsg"
  mkdir -p "$tmp/run" "$tmp/sys/module/thunderbolt/holders/thunderbolt_net" "$tmp/sys/class/dmi/id" "$tmp/sys/bus/thunderbolt/devices"
  echo live >"$tmp/sys/module/thunderbolt/initstate"
  echo SHWSA >"$tmp/sys/class/dmi/id/board_name"; echo "$1" >"$tmp/sys/class/dmi/id/bios_version"
  echo "6: tb inet 10.0.0.1/24 scope global" >"$tmp/address"
  chip 0x1 0x1
  device $A 0x158d 1 node1; device $B 0x158e 2 "${2-node1}"
  sed -e "s#/sys/#$tmp/sys/#g" -e "s#/run/#$tmp/run/#g" -e "s#/dev/kmsg#$tmp/kmsg#" -e "s#^PATH=.*#PATH=$tmp/bin:$PATH#" \
    -e 's/^SHA=.*/SHA=cafe/' "$here/ms-s1-usb4" >"$tmp/ms-s1-usb4"
}
chip() {  # chip ANSWER ANSWER: what the module logs for its test and the two routers
  { echo "bos_usb4h2h: SMU test message: response 0x1, arg0 0x1234 -> 0x1235 (expect 0x1235)"
    echo "bos_usb4h2h: router 0x1500003: USB config update 0xD44EC mask 0xC000 value 0xc000 -> response $1, args back 000d44ec"
    echo "bos_usb4h2h: router 0x1700003: USB config update 0xD44EC mask 0xC000 value 0xc000 -> response $2, args back 000d44ec"; } >"$tmp/chip"
}
run() { out=$(bash "$tmp/ms-s1-usb4" "$@" 2>&1); rc=$?; }
check() {  # check NAME CONDITION
  if eval "$2"; then pass=$((pass + 1)); else fail=$((fail + 1)); printf 'FAIL %s (exit %s)\n%s\n%s\n' "$1" "$rc" "$out" "$(cat "$tmp/calls")"; fi
}
has() { case "$out" in *"$1"*) return 0 ;; *) return 1 ;; esac; }
links_kept() { ! grep -q '^modprobe -r' "$tmp/calls" && ! was_reset $A && ! was_reset $B; }
refused() { [ "$rc" = 2 ] && has "$1" && links_kept; }
was_reset() { [ "$(cat "$tmp/sys/bus/pci/devices/$1/reset")" = 1 ]; }
driver_back() { [ "$(tail -2 "$tmp/calls" | tr '\n' ';')" = "modprobe thunderbolt;modprobe thunderbolt_net;" ]; }

box 1.13; run status
check "status" '[ $rc = 0 ] && has "tb1 to node1 20.0 Gb/s x2 up" && has "tb2 to node1" && [ ! -s "$tmp/calls" ]'
box 1.13; run on
check "on: both reset, the state kept" '[ $rc = 0 ] && was_reset $A && was_reset $B && has "setting this boot: on"'
check "on: tested before the driver went" '[ "$(head -4 "$tmp/calls" | tr "\n" ";")" = "insmod test_only=1;rmmod bos_usb4h2h;modprobe -r thunderbolt_net;modprobe -r thunderbolt;" ]'
check "on: reset_method put back" '[ "$(cat "$tmp/sys/bus/pci/devices/$A/reset_method")" = "acpi pm" ] && driver_back'
box 1.13; run off; check "off" '[ $rc = 0 ] && was_reset $A && has "setting this boot: off"'
box 1.13; run test; check "test sends only the test message" '[ $rc = 0 ] && links_kept && ! grep -q enable "$tmp/calls"'

box 1.14
for c in test on off; do run $c; check "another BIOS: $c refused" 'refused "BIOS 1.14 was never tried" && [ ! -s "$tmp/calls" ]'; done
MS_S1_USB4_ANY_BIOS=1 run on; check "another BIOS, asked for" '[ $rc = 0 ] && was_reset $A'
for e in ds4 ds4-server ds4-bench tensorfold-nati tf-dsv41-lanes tf-dsv41-layer; do
  box 1.13; stub pgrep "grep -qxE \"\$2\" <<<$e"; run on; check "$e runs: refused" 'refused "an engine is running"'
done
stub pgrep 'exit 3'; box 1.13; run on; check "pgrep fails: refused" 'refused "cannot tell whether an engine"'
stub pgrep 'exit 1'
box 1.13; mkdir "$tmp/sys/module/thunderbolt/holders/other"; run on; check "another user of the driver: refused" 'refused "other uses the USB4 driver"'
box 1.13; echo DEVTYPE=thunderbolt_device >"$tmp/sys/bus/thunderbolt/devices/2-2/uevent"; run on; check "a dock instead of the box: refused" 'refused "node1 is plugged"'
box 1.13; rm "$tmp/sys/module/thunderbolt/initstate"; run on; check "a built-in driver: refused" 'refused "not a loaded module"'
box 1.13 ""; run off; check "off with a cable out" '[ $rc = 0 ] && was_reset $A && was_reset $B'
box 1.13 ""; run on; check "one cable empty: refused" 'refused "no box on the other end"'
box 1.13; : >"$tmp/unsigned"; run on; check "a module that does not load: refused" 'refused "the module does not load"'
box 1.13; echo "SMU silent" >"$tmp/chip"; run on; check "an unexpected SMU answer: refused" 'refused "unexpected SMU answer"'
box 1.13; mkdir "$tmp/sys/bus/thunderbolt/devices/0-1"; echo DEVTYPE=thunderbolt_device >"$tmp/sys/bus/thunderbolt/devices/0-1/uevent"
echo "Fast Disk" >"$tmp/sys/bus/thunderbolt/devices/0-1/device_name"
run on; check "a disk on a rear port: refused" 'refused "Fast Disk is plugged"'
box 1.13; chip 0x1 0xfe; run on; check "a router refuses: nothing reset, driver back" '[ $rc = 2 ] && ! was_reset $A && driver_back'
box 1.13; rm "$tmp/sys/bus/pci/devices/$B/reset"; mkdir "$tmp/sys/bus/pci/devices/$B/reset"  # writing to it fails
run on; check "a failed second reset: its method and the driver back" '[ $rc = 2 ] && was_reset $A && driver_back && [ "$(cat "$tmp/sys/bus/pci/devices/$B/reset_method")" = "acpi pm" ]'
box 1.13; : >"$tmp/asked"; stub ip "echo \"\$5\" >>'$tmp/asked'; [ \$(wc -l <'$tmp/asked') = 9 ] || cat '$tmp/address'"  # one gap
run on; check "a link that drops again is waited for" '[ $rc = 0 ] && [ "$(sort "$tmp/asked" | uniq -c | tr -s " " | tr "\n" ";")" = " 17 tb1; 16 tb2;" ]'
box 1.13; : >"$tmp/address"; run on; check "no address afterwards: reported" '[ $rc = 2 ] && has "not up with an address"'

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
