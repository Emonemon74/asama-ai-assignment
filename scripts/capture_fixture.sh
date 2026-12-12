#!/usr/bin/env bash
# Capture this Linux machine's hardware outputs into a fixture directory, so HWQA
# can replay it anywhere (tests, demos on macOS). Serial numbers are not copied.
#   scripts/capture_fixture.sh fixtures/my-laptop
set -euo pipefail
OUT=${1:?usage: capture_fixture.sh OUTPUT_DIR}
mkdir -p "$OUT/commands" "$OUT/files"
run() { local key=$1; shift; if command -v "$1" >/dev/null; then LC_ALL=C "$@" > "$OUT/commands/$key.txt" 2>/dev/null || rm -f "$OUT/commands/$key.txt"; fi; }
run lscpu_json lscpu -J
run lscpu lscpu
run free free -b
run lsblk lsblk -J -b -o NAME,SIZE,TYPE,MODEL,ROTA,TRAN,MOUNTPOINT,FSTYPE
run lspci lspci -mm -nn
run lsusb lsusb
run df df -B1 -x tmpfs -x devtmpfs -x squashfs -x overlay
run nvidia_smi nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if sudo -n true 2>/dev/null; then run dmidecode_memory sudo -n dmidecode -t memory; fi
[ -f "$OUT/commands/dmidecode_memory.txt" ] && sed -i -E 's/(Serial Number:).*/\1 REDACTED/' "$OUT/commands/dmidecode_memory.txt"
copy() { for f in $1; do [ -r "$f" ] && [ -f "$f" ] && mkdir -p "$OUT/files$(dirname "$f")" && cat "$f" > "$OUT/files$f" 2>/dev/null || true; done; }
copy "/etc/os-release /proc/cpuinfo /proc/meminfo /proc/sys/kernel/osrelease"
for f in sys_vendor product_name product_version board_vendor board_name bios_vendor bios_version bios_date chassis_type; do copy "/sys/class/dmi/id/$f"; done
for b in /sys/class/power_supply/BAT*; do for f in status capacity energy_full energy_full_design charge_full charge_full_design cycle_count technology manufacturer model_name; do copy "$b/$f"; done; done
for n in /sys/class/net/*; do copy "$n/operstate $n/speed"; [ -d "$n/wireless" ] && mkdir -p "$OUT/files$n/wireless" && touch "$OUT/files$n/wireless/.keep"; done
for z in /sys/class/thermal/thermal_zone*; do copy "$z/temp $z/type"; done
for d in /sys/block/*; do copy "$d/size $d/queue/rotational"; done
for c in /sys/class/drm/card[0-9]; do [ -e "$c" ] && mkdir -p "$OUT/files$c" && touch "$OUT/files$c/.keep"; done
echo "captured into $OUT"
