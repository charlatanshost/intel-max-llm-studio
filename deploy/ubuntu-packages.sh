#!/usr/bin/env bash
# Installs what setup.sh needs on Ubuntu 24.04: build tools, Intel's GPU libraries and the oneAPI parts for the engine.
# It adds Intel's source for GPU libraries. It does not install the kernel driver for the card, see the README.
# Run it as your normal user; it uses sudo. Anything already installed is left as it is.
set -euo pipefail

# The versions this project was built and tested with. Newer ones are untested.
ONEAPI=(intel-oneapi-compiler-dpcpp-cpp-2026.1 intel-oneapi-mkl-devel-2026.1 intel-oneapi-dnnl-devel-2026.0)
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
sudo apt-get install -y git cmake g++ make curl gpg ca-certificates pkg-config python3-venv

if ! has_source repositories.intel.com/gpu/ubuntu; then
    add_source https://repositories.intel.com/gpu/intel-graphics.key /usr/share/keyrings/intel-graphics.gpg \
        "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu $GPU_SUITE unified" \
        /etc/apt/sources.list.d/intel-gpu.list
fi
sudo apt-get update
sudo apt-get install -y --no-upgrade libze1 libze-dev libze-intel-gpu1 intel-opencl-icd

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
    "${apt[@]}" install -y --no-install-recommends "${ONEAPI[@]}"
}
if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
    echo "oneAPI is already installed; leaving it as it is."
else
    oneapi
fi
echo "Done. Next: ./setup.sh --check"
