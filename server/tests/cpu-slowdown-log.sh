#!/usr/bin/env bash
# Records what the CPU reports when its busiest core falls below 1.5 GHz. Only reads; changes no settings.
#   sudo ./cpu-slowdown-log.sh [minutes, default 30]
# Needs msr-tools. Values are the raw registers:
#   0x19c core thermal status, 0x1b1 package thermal status, 0x64f limit reasons,
#   0x198 current ratio, 0x770/0x771/0x774 hardware-managed clock: enabled, range, request
set -u
(( EUID == 0 )) || { echo "Run this with sudo." >&2; exit 1; }
modprobe msr || exit 1
OUT=$(dirname "$(readlink -f "$0")")/../cpu-slowdown.log
regs() {
    local r
    for r in 0x19c 0x1b1 0x64f 0x198 0x770 0x771 0x774; do printf ' %s=%s' "$r" "$(rdmsr -p "$1" "$r" 2>/dev/null || echo n/a)"; done
}
end=$(( SECONDS + ${1:-30} * 60 ))
state=start
echo "== $(date '+%F %T') logging for ${1:-30} minutes" | tee -a "$OUT"
while (( SECONDS < end )); do
    # busiest core over half a second, and its clock
    read -r cpu busy < <(awk 'FNR==NR{if(/^cpu[0-9]/)i[$1]=$5+$6;if(/^cpu[0-9]/){t=0;for(k=2;k<=9;k++)t+=$k;a[$1]=t};next}
        /^cpu[0-9]/{t=0;for(k=2;k<=9;k++)t+=$k;d=t-a[$1];b=d>0?100*(1-($5+$6-i[$1])/d):0;if(b>m){m=b;c=substr($1,4)}}
        END{printf "%d %d\n",c,m}' /proc/stat <(sleep 0.5; cat /proc/stat))
    mhz=$(( $(cat "/sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_cur_freq") / 1000 ))
    if (( busy < 60 )); then continue; fi
    if (( mhz < 1500 )); then now=slow; else now=normal; fi
    if [[ $now != "$state" || $now == slow ]]; then
        echo "$(date '+%T') $now cpu$cpu busy $busy% $mhz MHz$(regs "$cpu")" | tee -a "$OUT"
        [[ $now == slow ]] && sleep 2
    fi
    state=$now
done
echo "== $(date '+%F %T') finished" | tee -a "$OUT"
