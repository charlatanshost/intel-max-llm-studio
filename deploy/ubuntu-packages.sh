#!/usr/bin/env bash
# Installs what setup.sh needs on Ubuntu 24.04: build tools, Intel's GPU libraries and the oneAPI parts for the engine.
# It adds Intel's source for GPU libraries. It does not install the kernel driver for the card, see the README.
# The Intel versions are fixed in intel-packages.txt. If the folder intel-packages/ exists next to setup.sh, with the .deb files from
# that list in gpu/ and oneapi/, they are installed from there instead of from Intel's servers.
# Run it as your normal user; it uses sudo. Anything already installed is left as it is.
set -euo pipefail

ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
PINS=$ROOT/deploy/intel-packages.txt
SAVED=$ROOT/intel-packages
GPU_SUITE=noble/lts/2523

# shellcheck disable=SC1091
if [[ $(. /etc/os-release && echo "$ID $VERSION_ID") != "ubuntu 24.04" ]]; then
    echo "This script is for Ubuntu 24.04. On another system, install the packages it lists by hand." >&2
    exit 1
fi

has_source() { grep -rqs "$1" /etc/apt/sources.list /etc/apt/sources.list.d; }
add_source() { # key address, key file, source line, list file
    curl -fsSL "$1" | sudo gpg --yes --dearmor -o "$2"
    sudo chmod 644 "$2"
    echo "$3" | sudo tee "$4" >/dev/null
}

sudo apt-get update
sudo apt-get install -y --no-upgrade git cmake g++ make curl gpg ca-certificates pkg-config python3-venv poppler-utils

saved() { # group: checks the saved files of a group and lists the ones to install, without the kernel driver and its tools
    local group pkg version sum files=()
    while read -r group pkg version sum; do
        [[ $group == "$1" && $pkg != intel-i915-dkms && $pkg != intel-fw-gpu && $pkg != xpu-smi ]] || continue
        files=("$SAVED/$group/${pkg}_${version}_"*.deb)
        if ! echo "$sum  ${files[0]}" | sha256sum --check --status 2>/dev/null; then
            echo "Missing or damaged: $SAVED/$group/${pkg}_${version}" >&2
            return 1
        fi
        echo "${files[0]}"
    done < "$PINS"
}

# Keeps apt on the tested versions of the card's driver and libraries, now and in later upgrades. It never downgrades anything.
awk '$1 == "gpu" { printf "Package: %s\nPin: version %s\nPin-Priority: 900\n\n", $2, $3 }' "$PINS" |
    sudo tee /etc/apt/preferences.d/intel-max-gpu >/dev/null

if [[ $(dpkg-query -W -f='${db:Status-Abbrev}\n' libze-intel-gpu1 libze-dev intel-opencl-icd 2>/dev/null | grep -c '^ii') == 3 ]]; then
    echo "Intel's GPU libraries are already installed; leaving them as they are."
elif [[ -d $SAVED/gpu ]]; then
    list=$(saved gpu)
    mapfile -t files <<< "$list"
    sudo apt-get install -y --no-install-recommends "${files[@]}"
else
    if ! has_source repositories.intel.com/gpu/ubuntu; then
        add_source https://repositories.intel.com/gpu/intel-graphics.key /usr/share/keyrings/intel-graphics.gpg \
            "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu $GPU_SUITE unified" \
            /etc/apt/sources.list.d/intel-gpu.list
    fi
    sudo apt-get update
    sudo apt-get install -y --no-upgrade libze1 libze-dev libze-intel-gpu1 intel-opencl-icd
fi

oneapi() {
    # Intel's oneAPI source is only used here and is not added to the system: the versions are fixed, and a mistake in its package
    # list stops apt from working at all. On 2026-12-28 it had extra blank lines, which apt took for an empty entry.
    # They are removed after apt has checked the signature. The packages themselves are still checked against the list.
    local dir list repair
    # Leaves one blank line between entries and changes nothing else. Stops if any entry is incomplete.
    repair='
import re, sys
path = sys.argv[1]
entries = re.split(r"\n{2,}", open(path, encoding="utf-8").read().strip("\n"))
if any(len(re.findall("^" + f + ": ", e, re.M)) != 1 for e in entries for f in ("Package", "Version", "Filename", "SHA256")):
    sys.exit("The package list from Intel is damaged in a way this script does not know. Nothing was installed from it.")
open(path, "w", encoding="utf-8").write("\n\n".join(entries) + "\n")
'
    dir=$(mktemp -d)
    # shellcheck disable=SC2064
    trap "sudo rm -rf '$dir'" EXIT
    chmod 755 "$dir"
    mkdir -p "$dir/lists/partial"
    curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | gpg --yes --dearmor -o "$dir/key.gpg"
    echo "deb [arch=amd64 signed-by=$dir/key.gpg] https://apt.repos.intel.com/oneapi all main" > "$dir/oneapi.list"
    chmod 644 "$dir/key.gpg" "$dir/oneapi.list"
    local apt=(sudo apt-get -o Dir::Etc::sourcelist="$dir/oneapi.list" -o Dir::Etc::sourceparts=- -o Dir::State::lists="$dir/lists"
               -o Dir::Cache::pkgcache= -o Dir::Cache::srcpkgcache= -o Acquire::GzipIndexes=false)
    "${apt[@]}" update || echo "Continuing with a repaired copy of the package list."
    for list in "$dir"/lists/*_Packages; do
        [[ -s $list ]] || { echo "Intel's package list could not be downloaded or verified." >&2; exit 1; }
        sudo python3 -I -c "$repair" "$list"
    done
    local pins
    mapfile -t pins < <(awk '$1 == "oneapi" { print $2 "=" $3 }' "$PINS")
    "${apt[@]}" install -y --no-install-recommends "${pins[@]}"
}
if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
    echo "oneAPI is already installed; leaving it as it is."
elif [[ -d $SAVED/oneapi ]]; then
    list=$(saved oneapi)
    mapfile -t files <<< "$list"
    sudo apt-get install -y --no-install-recommends "${files[@]}"
else
    oneapi
fi
echo "Done. Next: ./setup.sh --check"
