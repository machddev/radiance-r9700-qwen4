#!/usr/bin/env bash
# Optional OverDrive tuning for AMD Radeon AI PRO R9700 (PCI device 0x7551, gfx1201).
# Requires kernel parameter: amdgpu.ppfeaturemask=0xfff7ffff
#
# Commit order matters on RDNA 4 amdgpu SMU:
#   high wakeup -> manual -> power1_cap -> vo/mclk -> commit -> auto
# Writing power1_cap AFTER pp_od_clk_voltage resets live MCLK to stock 1258 MHz.
# Adjust OFFSET / MCLK / CAP_UW conservatively for your silicon & cooling.
set -u
OFFSET="${OD_OFFSET:-vo -70}"
MCLK="${OD_MCLK:-m 1 1380}"
CAP_UW="${OD_CAP_UW:-330000000}"
rc=0

for d in /sys/bus/pci/drivers/amdgpu/0000:*; do
  [ "$(cat "$d/device" 2>/dev/null)" = "0x7551" ] || continue
  for _ in $(seq 1 30); do [ -e "$d/pp_od_clk_voltage" ] && break; sleep 1; done
  [ -e "$d/pp_od_clk_voltage" ] || { echo "${d##*/}: no OverDrive interface" >&2; rc=1; continue; }
  echo on        > "$d/power/control"
  echo high      > "$d/power_dpm_force_performance_level"
  echo manual    > "$d/power_dpm_force_performance_level"
  for h in "$d"/hwmon/hwmon*; do echo "$CAP_UW" > "$h/power1_cap"; done
  echo "$OFFSET" > "$d/pp_od_clk_voltage"
  echo "$MCLK"   > "$d/pp_od_clk_voltage"
  echo c         > "$d/pp_od_clk_voltage"
  echo auto      > "$d/power_dpm_force_performance_level"
  echo "${d##*/}: $(grep -A1 OD_VDDGFX "$d/pp_od_clk_voltage" | tail -1), $(grep -A2 OD_MCLK "$d/pp_od_clk_voltage" | tail -1), cap $(( $(cat "$d"/hwmon/hwmon*/power1_cap) / 1000000 )) W"
done
exit $rc
