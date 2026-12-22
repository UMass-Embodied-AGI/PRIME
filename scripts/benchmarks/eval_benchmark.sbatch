#!/usr/bin/env bash
#SBATCH -J eval-benchmark
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 24
#SBATCH --mem=192G
#SBATCH --requeue
# LIBERO evaluation of a model on the visible GPUs; rerunning into the same OUT resumes.
#   EVAL=configs/eval/libero.json MODEL=<hf dir> OUT=<results dir> bash scripts/benchmarks/eval_benchmark.sbatch
# Required:
#   HARNESS_PYTHON            Python with vLLM and cuRobo
#   WORK_DIR                  contains envs/libero and envs/mesa
# Optional:
#   PLANNER_ENV_SCRIPT        sourced by the planner services (may set CUROBO_OVERLAY); optional
#   LIBERO_BENCH_PYTHON       default $WORK_DIR/envs/libero/bin/python
#   PORT                      first vLLM port tried (default 18000)
set -uo pipefail
: "${MODEL:?hf dir}" "${OUT:?results directory}"
: "${EVAL:?an eval config, configs/eval/libero.json}"
ROOT=${ROOT:-$(cd "$(dirname "$0")/../.." && pwd -P)}
# sbatch copies the script: then the git checkout sbatch was run from
[ -f "$ROOT/benchmark_envs/factory.py" ] || ROOT=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null)
[ -f "$ROOT/benchmark_envs/eval_config.py" ] || { echo "ROOT=${ROOT:-} is not a PRIME worktree with benchmark_envs; set ROOT"; exit 1; }
source "$ROOT/scripts/deployment/launch.sh" || exit 1
prime_prepare_paths ROOT OUT MODEL HARNESS_PYTHON PLANNER_ENV_SCRIPT WORK_DIR LIBERO_BENCH_PYTHON || exit 1
: "${HARNESS_PYTHON:?the harness Python (required)}" "${WORK_DIR:?the benchmark environments work dir (required)}"
LIBERO_BENCH_PYTHON=${LIBERO_BENCH_PYTHON:-$WORK_DIR/envs/libero/bin/python}
PORT=${PORT:-18000}
JOB=${SLURM_JOB_ID:-local_$$}
RESTART=${SLURM_RESTART_COUNT:-0}
NAME=$(basename "$MODEL")
mkdir -p "$OUT"
ALL_GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
[ ${#ALL_GPUS[@]} -gt 0 ] || ALL_GPUS=(0)
TP=${#ALL_GPUS[@]}
case $EVAL in /*) ;; *) [ -f "$EVAL" ] || EVAL=$ROOT/$EVAL ;; esac
VARS=$(cd "$ROOT" && PYTHONPATH=$ROOT "$HARNESS_PYTHON" -m benchmark_envs.eval_config prepare "$EVAL" --out-dir "$OUT") \
    || { echo "eval config $EVAL"; exit 1; }
eval "$VARS"
PER_GPU=$EVAL_SIMS_PER_GPU GPU_UTIL=$EVAL_GPU_UTIL
LIBERO_EVAL_CONFIG=$EVAL_AGENT_CONFIG LIBERO_EPISODES=$EVAL_EPISODES
# an episode process outlives the agent's wall-time budget (the agent ends itself there) by at most 30 minutes
EPISODE_TIMEOUT=$(python3 -c "import json,sys; print(int(json.load(open(sys.argv[1]))['max_wall_time_seconds']) + 1800)" \
    "$LIBERO_EVAL_CONFIG")
MAX_SESSIONS=$((EVAL_MAX_SESSIONS_PER_VLLM_GPU * TP))
SESSIONS=$((PER_GPU * TP))
if [ $SESSIONS -gt $MAX_SESSIONS ]; then
    echo "PER_GPU=$PER_GPU x $TP GPUs = $SESSIONS sessions on the vLLM server exceeds MAX_SESSIONS=$MAX_SESSIONS (KV cache);" \
         "running $MAX_SESSIONS"
    SESSIONS=$MAX_SESSIONS
fi
VLLM_PORT=$(prime_find_port "$PORT") || exit 1
LOCAL=$(mktemp -d "${TMPDIR:-/tmp}/eval_benchmark_$JOB.XXXXXX") || exit 1
mkdir "$LOCAL/planner" || exit 1

PIDS=()
trap 'kill ${PIDS[*]} 2>/dev/null; wait ${PIDS[*]} 2>/dev/null; rm -rf "$LOCAL"' EXIT
for k in $(seq 0 $((TP - 1))); do
    ( [ -n "$PLANNER_ENV_SCRIPT" ] && [ -f "$PLANNER_ENV_SCRIPT" ] && source "$PLANNER_ENV_SCRIPT" > /dev/null 2>&1
      export CUDA_VISIBLE_DEVICES=${ALL_GPUS[$k]} OMP_NUM_THREADS=2
      export PYTHONPATH=$ROOT${CUROBO_OVERLAY:+:$CUROBO_OVERLAY}
      cd "$ROOT" && exec "$HARNESS_PYTHON" -u -m agent_runtime.motion.planner_service serve --socket-dir "$LOCAL/planner" --index $k
    ) > "$OUT/planner_${JOB}_r${RESTART}_$k.log" 2>&1 &
    PIDS+=($!)
done

export PATH=$(dirname "$HARNESS_PYTHON"):$PATH HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
CMD=$(cd "$ROOT" && PYTHONPATH=$ROOT "$HARNESS_PYTHON" - <<PY
import shlex, importlib.util
from agent_runtime.config import load_config
spec = importlib.util.spec_from_file_location('serve_vllm', '$ROOT/scripts/deployment/serve_vllm.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
config = load_config('$LIBERO_EVAL_CONFIG')
c = mod.command(config, model_path='$MODEL', vllm_bin='$(dirname "$HARNESS_PYTHON")/vllm', host='127.0.0.1',
                port=$VLLM_PORT, gpu_memory_utilization=$GPU_UTIL, max_num_seqs=$((SESSIONS + 2)))
print(shlex.join(c + ['--tensor-parallel-size', '$TP',
                      '--enable-prefix-caching', '--mm-processor-cache-gb', '0', '--limit-mm-per-prompt', '{"image":200}']))
PY
) || exit 1
CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${ALL_GPUS[*]}") eval "$CMD" > "$OUT/vllm_${JOB}_r${RESTART}_$NAME.log" 2>&1 &
VLLM=$!
PIDS+=($VLLM)
for i in $(seq 1 360); do
    kill -0 $VLLM 2>/dev/null || break
    curl -sf http://127.0.0.1:$VLLM_PORT/health > /dev/null && break
    sleep 5
done
# ready only if this job's server is alive and the server on the port serves this model's checkpoint
root=$(curl -sf http://127.0.0.1:$VLLM_PORT/v1/models | python3 -c "import json,sys; print(json.load(sys.stdin)['data'][0]['root'])" 2>/dev/null)
if ! kill -0 $VLLM 2>/dev/null || [ "$root" != "$MODEL" ]; then
    echo "vLLM $NAME not ready on port $VLLM_PORT (server alive: $(kill -0 $VLLM 2>/dev/null && echo yes || echo no);" \
         "port serves: ${root:-nothing}; expected $MODEL)"
    tail -30 "$OUT/vllm_${JOB}_r${RESTART}_$NAME.log"; exit 1
fi
echo "vLLM ready $(date -u +%T)"

# cuRobo's robot configs as the planner services find them (their environment script and PYTHONPATH)
CUROBO=$( ( [ -n "$PLANNER_ENV_SCRIPT" ] && [ -f "$PLANNER_ENV_SCRIPT" ] && source "$PLANNER_ENV_SCRIPT" > /dev/null 2>&1
            PYTHONPATH=${CUROBO_OVERLAY:-} "$HARNESS_PYTHON" -c \
  "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('curobo').origin).parent / 'content/configs/robot')" ) ) \
  || { echo "no cuRobo in HARNESS_PYTHON with PLANNER_ENV_SCRIPT"; exit 1; }
COMMON=(PYTHONPATH="$ROOT" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
        PRIME_WORKER_PYTHON="$HARNESS_PYTHON" PRIME_PLANNER_SOCKET_DIR="$LOCAL/planner"
        PRIME_CUROBO_ROBOT_CONFIGS="$CUROBO")
MESA=$WORK_DIR/envs/mesa
# LIBERO renders on the CPU (Mesa llvmpipe)
LIBERO_ENV=(LIBERO_CONFIG_PATH="$WORK_DIR/envs/libero/etc/libero" LD_LIBRARY_PATH="$MESA/lib"
            __EGL_VENDOR_LIBRARY_FILENAMES="$MESA/share/glvnd/egl_vendor.d/50_mesa.json" LIBGL_DRIVERS_PATH="$MESA/lib/dri"
            GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=4 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
            EGL_PLATFORM=device MUJOCO_EGL_DEVICE_ID=0 XDG_RUNTIME_DIR="${TMPDIR:-/tmp}/xdg_$USER" CUDA_VISIBLE_DEVICES=)
mkdir -p -m 700 "${TMPDIR:-/tmp}/xdg_$USER"

run_one() {   # <episode json line>
    local line=$1 name dir config
    name=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['name'])" "$line")
    dir=$OUT/$NAME/libero/$name; config=$dir/config.json
    rm -rf "$dir"; mkdir -p "$dir"
    # the episode's config: the eval's agent config with the episode's benchmark fields merged into its benchmark block
    python3 -c "import json,sys; json.dump({'extends': sys.argv[1], 'benchmark': json.loads(sys.argv[2])['benchmark']},
                open(sys.argv[3], 'w'), indent=1)" "$LIBERO_EVAL_CONFIG" "$line" "$config"
    ( cd "$ROOT" && env "${COMMON[@]}" "${LIBERO_ENV[@]}" timeout "$EPISODE_TIMEOUT" "$LIBERO_BENCH_PYTHON" -m agent_runtime.cli \
          --config "$config" --model-base-url http://127.0.0.1:$VLLM_PORT/v1 --output-dir "$dir/run" ) > "$dir/episode.log" 2>&1
    local summary result
    summary=$(ls "$dir"/run/summary.json 2>/dev/null)
    if [ -n "$summary" ]; then
        # a failed model request is not an outcome: kept as infra_error.json, so the episode stays unfinished
        result=summary.json
        python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('infra_error') else 1)" "$summary" \
            && result=infra_error.json
        cp "$summary" "$dir/$result"
    fi
    rm -rf "$dir"/run/observation_data
}
RUNNING=()   # the pids of the running episodes
count_running() {   # drops the ended episodes from RUNNING
    local p live alive=()
    live=" $(jobs -rp | tr '\n' ' ') "
    for p in "${RUNNING[@]}"; do [[ $live == *" $p "* ]] && alive+=("$p"); done
    RUNNING=("${alive[@]}")
}
while read -r line; do
    [ -n "$line" ] || continue
    name=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['name'])" "$line")
    [ -f "$OUT/$NAME/libero/$name/summary.json" ] && continue
    while count_running; [ ${#RUNNING[@]} -ge $SESSIONS ]; do sleep 5; done
    run_one "$line" &
    RUNNING+=($!)
done < "$LIBERO_EPISODES"
while [ "$(jobs -rp | wc -l)" -gt ${#PIDS[@]} ]; do sleep 10; done
