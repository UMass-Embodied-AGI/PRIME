#!/usr/bin/env bash
# Builds the Isaac Sim 6.1 environment RoboDojo runs in (ROBODOJO_ENV). Required, no defaults:
#   ROBODOJO_ROOT  the RoboDojo checkout with this directory's patches applied
#   ROBODOJO_ENV   the environment to create (uv project environment of Isaac Lab)
#   BUILD_CUDA     a CUDA 12.8 toolkit (bin/nvcc, targets/x86_64-linux/{include,lib}) to compile cuRobo with
#   UV             the uv binary
# STEPS="lab robodojo curobo link" runs every step; give a subset to resume from one. link puts PRIME_Code and
# the two env configs of integrations/robodojo into the RoboDojo checkout as symlinks.
set -euo pipefail
: "${ROBODOJO_ROOT:?}" "${ROBODOJO_ENV:?}" "${BUILD_CUDA:?}" "${UV:?}" "${STEPS:?set STEPS, e.g. \"lab robodojo curobo link\"}"
ROBODOJO_ROOT=$(cd "$ROBODOJO_ROOT" && pwd -P)
[[ $ROBODOJO_ENV = /* ]] || ROBODOJO_ENV=$PWD/$ROBODOJO_ENV
for step in $STEPS; do
    if [[ $step == lab && ( -e $ROBODOJO_ENV || -L $ROBODOJO_ENV ) ]]; then
        echo "Choose a new ROBODOJO_ENV for lab, or omit lab from STEPS to resume." >&2
        exit 1
    fi
done
link_policy_file() {
    if [[ -L $2 && $(readlink "$2") == "$1" ]]; then return; fi
    if [[ -e $2 || -L $2 ]]; then
        echo "Refusing to replace $2" >&2
        return 1
    fi
    ln -s "$1" "$2"
}
export UV_PROJECT_ENVIRONMENT=$ROBODOJO_ENV UV_HTTP_TIMEOUT=600
export PYTHONNOUSERSITE=1
echo "uv $($UV --version)"
for step in $STEPS; do
  echo "===== $step $(date -u +%T)"
  case $step in
    lab)
      # Isaac Lab v3.0.0-EA's own lock: Python 3.12, isaacsim 6.1.0.0, torch 2.11+cu128
      (cd "$ROBODOJO_ROOT/third_party/IsaacLab" && $UV sync --frozen --python 3.12 --extra isaacsim) ;;
    robodojo)
      $UV pip install --python "$ROBODOJO_ENV/bin/python" huggingface_hub transforms3d open3d msgpack-numpy msgpack \
        websockets opencv-python-headless pillow matplotlib scikit-learn omegaconf hydra-core pyyaml ninja cmake ;;
    curobo)
      # RoboDojo's own cuRobo submodule (third_party/curobo), used inside the simulator process
      export PATH=$ROBODOJO_ENV/bin:$BUILD_CUDA/bin:$PATH CUDA_HOME=$BUILD_CUDA
      export CPATH=$BUILD_CUDA/targets/x86_64-linux/include${CPATH:+:$CPATH}
      export LIBRARY_PATH=$BUILD_CUDA/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
      export TORCH_CUDA_ARCH_LIST="8.9;9.0;12.0" FORCE_CUDA=1 MAX_JOBS=16
      nvcc --version | tail -2
      $UV pip install --python "$ROBODOJO_ENV/bin/python" --no-build-isolation -e "$ROBODOJO_ROOT/third_party/curobo[cu12]" ;;
    link)
      M=$(cd "$(dirname "$0")/.." && pwd -P)
      link_policy_file "$M/PRIME_Code" "$ROBODOJO_ROOT/XPolicyLab/policy/PRIME_Code"
      link_policy_file "$M/env_cfg/arx_x5_prime.yml" "$ROBODOJO_ROOT/env_cfg/arx_x5_prime.yml"
      link_policy_file "$M/env_cfg/camera/camera_config_prime.yml" "$ROBODOJO_ROOT/env_cfg/camera/camera_config_prime.yml" ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
"$ROBODOJO_ENV/bin/python" -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ('isaacsim','isaaclab','torch','numpy','websockets','nvidia-curobo')]"
echo "compare with env61_freeze.txt in this directory"
