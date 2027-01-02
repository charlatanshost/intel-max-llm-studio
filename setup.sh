#!/usr/bin/env bash
# Sets up Local LLM Studio on a machine with an Intel Data Center GPU Max card.
#   ./setup.sh           do every step that is not done yet
#   ./setup.sh --check   only report what is ready and what is missing
# Run it as your normal user. Only the service step uses sudo, and it asks first.
set -euo pipefail

ROOT=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
SVC=local-llm-xpu
UNIT=/etc/systemd/system/$SVC.service
LISTEN=$ROOT/server/listen-address
SETVARS=/opt/intel/oneapi/setvars.sh
MINCLOCK=/sys/devices/system/cpu/intel_pstate/min_perf_pct
LLAMA_REPO=https://github.com/ggml-org/llama.cpp
LLAMA_COMMIT=aa16847d7c49c1094d076dc8e1cdd2413b485a98
TORCH=torch==2.13.0
TORCH_INDEX=https://download.pytorch.org/whl/xpu
PATCH=$ROOT/server/ouro-llama.cpp.patch
SRC=$ROOT/llama.cpp
# The engine folder the server uses, so that both always agree.
BUILD=$ROOT/$(sed -nE 's#^SYCL_BIN = ROOT / "(.*)/bin/llama-server"#\1#p' "$ROOT/server/gguf_engine.py")
PY=$ROOT/xpu-env/bin/python
# The container the server runs programs in, also from the server itself.
BOX=$(sed -nE 's/^IMAGE = "([^"]*)".*/\1/p' "$ROOT/server/sandbox.py")
VLLM=$(sed -nE 's/^IMAGE = "([^"]*)".*/\1/p' "$ROOT/server/vllm_engine.py")

missing=0
ok()   { printf '  ok       %s\n' "$1"; }
todo() { printf '  to do    %s\n' "$1"; }
bad()  { printf '  MISSING  %s\n           %s\n' "$1" "$2"; missing=1; }
note() { printf '  note     %s\n' "$1"; }
step() { printf '\n== %s\n' "$1"; }
ask()  { local a; read -r -p "$1 [y/N] " a </dev/tty && [[ $a == [yY]* ]]; }

env_ready()    { [[ -x $PY ]] && "$PY" -c 'import torch, transformers, fastapi, uvicorn' 2>/dev/null && packages_current && older_ready; }
# After an update of Studio, the installed packages can be older than requirements.txt asks for.
packages_current() {
    "$PY" - "$ROOT/requirements.txt" 2>/dev/null <<'PYEND'
import sys
from importlib.metadata import version
wanted = [s.split("==") for s in open(sys.argv[1]).read().split() if "==" in s and not s.startswith("torch")]
sys.exit(any(version(name) != v for name, v in wanted))
PYEND
}
older_ready() { [[ -d $ROOT/xpu-env/older/transformers ]]; }
engine_ready() { [[ -x $BUILD/bin/llama-server ]]; }

check() {
    step "Checking this machine"
    local d found=0
    for d in /sys/class/drm/card*/device; do
        [[ $(cat "$d/vendor" 2>/dev/null) == 0x8086 && $(cat "$d/device" 2>/dev/null) == 0x0bd? && -e ${d%/device}/lmem_total_bytes ]] || continue
        found=1
        ok "Intel Max card with $(( ($(cat "${d%/device}/lmem_total_bytes") + 536870912) / 1073741824 )) GB of its own memory"
    done
    (( found )) || bad "Intel Max card with Intel's own i915 kernel driver" "Ubuntu's built-in i915 does not run these cards. Install intel-i915-dkms, see the README, then reboot."
    if compgen -G '/dev/dri/renderD*' >/dev/null; then
        local r denied=0
        for r in /dev/dri/renderD*; do [[ -r $r && -w $r ]] || denied=1; done
        if (( denied )); then
            bad "Permission to use the card" "sudo usermod -aG render,video $(id -un)   then log out and back in"
        else
            ok "Permission to use the card"
        fi
    fi
    if [[ -f $SETVARS ]]; then ok "oneAPI toolkit"; else bad "oneAPI toolkit" "deploy/ubuntu-packages.sh installs it on Ubuntu 24.04. By hand: Intel's compiler, oneMKL and oneDNN."; fi
    local c
    for c in git cmake make g++ curl python3 pkg-config; do
        command -v "$c" >/dev/null || bad "$c" "sudo apt install $c"
    done
    command -v pdftotext >/dev/null || bad "pdftotext (reads attached PDF files)" "sudo apt install poppler-utils"
    if command -v python3 >/dev/null && ! python3 -c 'import ensurepip, venv' 2>/dev/null; then
        bad "Python virtual environments" "sudo apt install python3-venv"
    fi
    # Without these the engine still builds, but gives up direct access to the card's memory and says nothing.
    if command -v pkg-config >/dev/null && ! pkg-config --exists level-zero; then
        bad "Level Zero development files" "deploy/ubuntu-packages.sh installs them. By hand: sudo apt install libze-dev, from Intel's GPU driver repository."
    fi
    if ! engine_ready || ! env_ready; then
        local free=$(( $(df --output=avail -B1G "$ROOT" | tail -1) ))
        (( free >= 15 )) || bad "15 GB of free disk space, without models ($free GB free)" "Free some space, or move this folder to a larger disk."
    fi
    if python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
        ok "Python 3.12 or newer"
    else
        bad "Python 3.12 or newer" "Install python3.12 and python3.12-venv."
    fi
    if [[ $(cat /sys/kernel/mm/lru_gen/enabled 2>/dev/null) =~ 0x0*[1-9a-f] ]]; then
        note "MGLRU is on. Turn it off before loading models near the size of your RAM; see the guide."
    fi

    if [[ -r $MINCLOCK ]] && (( $(cat "$MINCLOCK") < 100 )); then
        note "The CPU may drop to its lowest clock while feeding the card. Setup offers a fix; see the guide."
    fi

    step "Checking the parts of the app"
    if env_ready; then ok "Python packages"; else todo "Python packages"; fi
    if engine_ready; then ok "Patched llama.cpp"; else todo "Patched llama.cpp"; fi
    if [[ -f $UNIT ]]; then ok "Service"; else todo "Service"; fi
    if sandbox_ready; then ok "Sealed container for programs"; else note "The sealed container for programs is not set up. It is optional."; fi
    if vllm_ready; then ok "vLLM for several chats at once"; else note "vLLM is not set up. It is optional."; fi
}

python_env() {
    env_ready && return
    step "Installing Python packages"
    # a venv that failed halfway has a python but no pip
    "$PY" -m pip --version >/dev/null 2>&1 || python3 -m venv --clear "$ROOT/xpu-env"
    "$PY" -m pip install "$TORCH" --index-url "$TORCH_INDEX"
    "$PY" -m pip install -r "$ROOT/requirements.txt"
    older_ready || "$PY" -m pip install --no-deps --target "$ROOT/xpu-env/older" -r "$ROOT/requirements-older.txt"
}

engine() {
    engine_ready && return
    step "Building the patched llama.cpp (this uses most of the CPU)"
    [[ -d $SRC/.git ]] || git clone "$LLAMA_REPO" "$SRC"
    if git -C "$SRC" apply --check -R "$PATCH" 2>/dev/null; then
        echo "The patch is already applied."
    else
        if [[ -n $(git -C "$SRC" status --porcelain --untracked-files=no) ]]; then
            echo "$SRC has other changes in it. Move it away and run this again." >&2
            exit 1
        fi
        git -C "$SRC" checkout --quiet "$LLAMA_COMMIT"
        git -C "$SRC" apply "$PATCH"
    fi
    set +u  # setvars.sh reads unset variables
    # shellcheck disable=SC1090
    source "$SETVARS" >/dev/null
    set -u
    cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
        -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF
    nice cmake --build "$BUILD" -j "$(nproc)" --target llama-server llama-fit-params test-backend-ops
}

service() {
    mkdir -p "$ROOT/gguf" "$ROOT/models"
    [[ -f $UNIT ]] && return
    step "Installing the service"
    if ask "Install it with sudo, and start it now and at every boot?"; then
        if [[ ! -f $LISTEN ]]; then
            echo "Only this computer can use the server. It has no login, so if you open it to your network, anyone"
            echo "there can chat, and download, run or delete models."
            if ask "Open it to your whole network?"; then echo 0.0.0.0 > "$LISTEN"; else echo 127.0.0.1 > "$LISTEN"; fi
        fi
        sed -e "s#CHANGE_ME#$(id -un)#" -e "s#/srv/local-llm#$ROOT#g" "$ROOT/deploy/$SVC.service" |
            sudo tee "$UNIT" >/dev/null
        sudo systemctl daemon-reload
        sudo systemctl enable --now "$SVC"
    else
        echo "Skipped. To start the server by hand: MODELS_DIR=$ROOT/models $PY $ROOT/server/server.py"
    fi
}

drafter() { # name for fetch_drafter.py, file name, what it does
    [[ -f $ROOT/gguf/draft/$2.dflash2.gguf ]] && return
    step "Draft model for $2 (optional)"
    echo "$3"
    if ask "Download it?"; then
        "$PY" -c 'import sentencepiece' 2>/dev/null || "$PY" -m pip install -r "$ROOT/requirements.txt"
        "$PY" "$ROOT/server/fetch_drafter.py" "$1" || echo "That did not work. Everything else still does; run this again to retry."
    fi
}

meaning() {
    [[ -f $ROOT/gguf/meaning/embeddinggemma-2-Q8_0.gguf ]] && return
    step "Finding document passages by meaning (optional)"
    echo "Questions about your documents then also find passages that use other words than the question. The download is 310 MB."
    if ask "Download it?"; then
        "$PY" "$ROOT/server/meaning.py" || echo "Everything else still works. You can also download it later, in the Documents window of a chat."
    fi
}

clock() {
    [[ -r $MINCLOCK ]] && (( $(cat "$MINCLOCK") < 100 )) || return 0
    step "CPU clock (optional)"
    echo "On our test machine the CPU sometimes fell to 800 MHz while feeding the card, which halved the speed."
    echo "Keeping it at its top clock while it works stopped that. It can use more power and run warmer."
    if ask "Keep the CPU at its top clock, now and after every reboot?"; then
        local f=/etc/tmpfiles.d/local-llm-cpu-clock.conf
        echo "w $MINCLOCK - - - - 100" | sudo tee "$f" >/dev/null
        echo 100 | sudo tee "$MINCLOCK" >/dev/null
        echo "To undo it, delete $f and reboot."
    fi
}

sandbox_ready() {
    command -v podman >/dev/null && [[ -e /var/lib/systemd/linger/$(id -un) ]] && podman image exists "$BOX" 2>/dev/null
}

sandbox() {
    sandbox_ready && return
    step "Sealed container for programs (optional)"
    echo "Lets swarm workers test programs they write, without internet and on a copy of your files."
    echo "It needs Podman and a 45 MB download, and lets your account keep background services without being logged in."
    if ask "Add it?"; then
        { command -v podman >/dev/null || sudo apt install -y podman uidmap dbus-user-session; } &&
            { [[ -e /var/lib/systemd/linger/$(id -un) ]] || sudo loginctl enable-linger "$(id -un)"; } &&
            { podman image exists "$BOX" || podman pull "$BOX"; } ||
            echo "That did not work. Everything else still does; run this again to retry."
    fi
}

vllm_ready() {
    command -v podman >/dev/null && [[ -e /var/lib/systemd/linger/$(id -un) ]] && podman image exists "$VLLM" 2>/dev/null
}

vllm() {
    vllm_ready && return
    step "vLLM, a second engine for several chats at once (optional)"
    echo "Full-size models answer one chat at a time without it. With it, eight chats with Qwen3-8B together ran 7 times as fast."
    echo "It needs Podman and about 17 GB of disk space, and lets your account keep background services without being logged in."
    if ask "Add it?"; then
        { command -v podman >/dev/null || sudo apt install -y podman uidmap dbus-user-session; } &&
            { [[ -e /var/lib/systemd/linger/$(id -un) ]] || sudo loginctl enable-linger "$(id -un)"; } &&
            { podman image exists "$VLLM" || podman pull "$VLLM"; } ||
            echo "That did not work. Everything else still does; run this again to retry."
    fi
}

icon() {
    local f=$HOME/.local/share/applications/local-llm-studio.desktop
    [[ -f $f ]] && return
    step "Adding the app icon"
    mkdir -p "${f%/*}"
    printf '%s\n' '[Desktop Entry]' Type=Application 'Name=Local LLM Studio' \
        'Comment=Load and chat with local models' "Exec=\"$ROOT/server/studio-launch\"" \
        Icon=applications-science Terminal=false 'Categories=Development;' > "$f"
}

case ${1:-} in
    --check) check; exit "$missing" ;;
    '') ;;
    *) sed -n '2,5s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
if (( EUID == 0 )); then echo "Run this as your normal user, not root." >&2; exit 1; fi
check
if (( missing )); then printf '\nInstall what is missing, then run this again.\n'; exit 1; fi
python_env
engine
drafter qwen3-8b Qwen3-8B "It makes Qwen3-8B reply about 60% faster in short chats. The download is about 2.3 GB."
drafter inkling-2-mini Inkling-2-Mini "It makes Inkling 2 Mini reply about 20% faster on average. The download is about 1 GB."
service
meaning

clock
sandbox
vllm
icon
if [[ -f $UNIT ]]; then
    printf '\nDone. Open Local LLM Studio from your apps, or go to http://localhost:8001\n'
else
    printf '\nDone. Once the server is running, go to http://localhost:8001\n'
fi
