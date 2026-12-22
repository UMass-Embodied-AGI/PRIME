#!/usr/bin/env bash
# LIBERO's simulator environment under $WORK_DIR, as eval_benchmark.sbatch runs it:
#   envs/libero   Python 3.10 with the packages of libero_env_freeze.txt (CPU torch) and LIBERO at its pinned commit
#                 (src/LIBERO, editable), LIBERO's config in envs/libero/etc/libero
#   envs/mesa     Mesa from conda-forge (libero_mesa_freeze.txt): LIBERO renders on the CPU through its EGL software device
#   WORK_DIR=<work dir> bash scripts/benchmarks/install_libero_env.sh
# Needs uv, micromamba, git and network access.
set -euo pipefail
: "${WORK_DIR:?the benchmark environments work dir}"
mkdir -p "$WORK_DIR"
WORK_DIR=$(cd "$WORK_DIR" && pwd -P)
HERE=$(cd "$(dirname "$0")" && pwd)
LIBERO_URL=https://github.com/Lifelong-Robot-Learning/LIBERO.git
LIBERO_COMMIT=8f1084e3132a39270c3a13ebe37270a43ece2a01
ENV=$WORK_DIR/envs/libero
CHECKOUT=$WORK_DIR/src/LIBERO
PACKAGE=$CHECKOUT/libero/libero  # LIBERO's tasks, initial states and assets

# Check every destination before changing any environment or checkout.
for dest in "$ENV" "$WORK_DIR/envs/mesa" "$CHECKOUT"; do
    if [[ -e $dest || -L $dest ]]; then
        echo "Refusing to replace $dest. Choose a fresh WORK_DIR." >&2
        exit 1
    fi
done
uv venv --python 3.10.22 "$ENV"
git clone -q "$LIBERO_URL" "$CHECKOUT"
git -C "$CHECKOUT" fetch -q origin "$LIBERO_COMMIT"
git -C "$CHECKOUT" checkout -q "$LIBERO_COMMIT"
grep -v '^-e ' "$HERE/libero_env_freeze.txt" \
  | uv pip install --python "$ENV/bin/python" --torch-backend=cpu --no-deps -r -
uv pip install --python "$ENV/bin/python" --no-deps -e "$CHECKOUT" -C editable_mode=compat

# robosuite logs to the hard-coded /tmp/robosuite.log at import, which on a shared machine may belong to another user
# and then fails every import: switch the file log off
MACROS=$("$ENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/robosuite/macros.py
sed -i 's/^FILE_LOGGING_LEVEL = "DEBUG"/FILE_LOGGING_LEVEL = None/' "$MACROS"
grep -q '^FILE_LOGGING_LEVEL = None' "$MACROS"

# LIBERO's config: without one LIBERO asks for it at its first import and writes ~/.libero
mkdir -p "$ENV/etc/libero" "$WORK_DIR/datasets/libero"
cat > "$ENV/etc/libero/config.yaml" << YAML
benchmark_root: $PACKAGE
bddl_files: $PACKAGE/bddl_files
init_states: $PACKAGE/init_files
datasets: $WORK_DIR/datasets/libero
assets: $PACKAGE/assets
YAML

micromamba create --no-rc -y -q -p "$WORK_DIR/envs/mesa" -c conda-forge --file "$HERE/libero_mesa_freeze.txt"
echo "LIBERO environment ready: $ENV, $WORK_DIR/envs/mesa"
