# Shared by the evaluation launchers. Resolve paths before entering a simulator checkout.
prime_prepare_paths() {
    local key value
    for key in "$@"; do
        value=${!key:-}
        if [[ -n $value && $value != /* ]]; then
            printf -v "$key" '%s/%s' "$PWD" "$value"
        fi
    done
    : "${CUDA_VISIBLE_DEVICES:=0}"
    : "${PLANNER_ENV_SCRIPT:=}"
    : "${SIM_EXTRA_LD_LIBRARY_PATH:=}"
    : "${MESA_DIR:=}"
    if [[ -n $PLANNER_ENV_SCRIPT && ! -f $PLANNER_ENV_SCRIPT ]]; then
        echo "Planner environment script not found: $PLANNER_ENV_SCRIPT" >&2
        return 1
    fi
}

# The local simulator runs in its own process group. A monitor can stop the
# launcher without invoking a scheduler or matching unrelated command lines.
prime_cancel_job() {
    if [[ -n ${SLURM_JOB_ID:-} ]] && command -v scancel >/dev/null; then
        scancel "$SLURM_JOB_ID" && return
    fi
    kill -TERM "$$"
}

prime_find_port() {
    python3 - "$1" <<'PY'
import errno
import socket
import sys

first = int(sys.argv[1])
if not 1 <= first <= 65535:
    sys.exit(f"Invalid TCP port: {first}")
for port in range(first, 65536):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                continue
            sys.exit(f"Cannot bind localhost:{port}: {error}")
        print(port)
        break
else:
    sys.exit(f"No free TCP port starting at {first}")
PY
}
