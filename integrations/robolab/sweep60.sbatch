#!/usr/bin/env bash
#SBATCH -J robolab-sweep
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 24
#SBATCH --mem=192G
#SBATCH --requeue
# Runs one model on a list of RoboLab tasks: PRIME episodes inside RoboLab's evaluation loop (run.py, Isaac Sim
# 6.0.1), one simulator with one vLLM server and one cuRobo planner service.
#   EVAL=configs/eval/robolab.json MODEL=<hf dir> OUT=<dir> bash integrations/robolab/sweep60.sbatch  (or sbatch -o <log> ...)
#
# Outputs (RoboLab's layout) under $OUT/<model directory's name>/sim0/ and logs/. Resumable: a rerun queues only tasks
# with fewer than the eval config's num_runs results.
#
# Required environment:
#   ROBOLAB_ROOT              RoboLab's checkout
#   ROBOLAB_ENV               the Isaac Sim 6.0.1 environment RoboLab runs in (its bin/ goes first on PATH)
#   ROBOLAB_CACHE             a writable cache directory (Kit's XDG cache, Warp's kernels)
#   HARNESS_PYTHON            the harness's Python (vLLM, cuRobo planner service, python_exec workers)
# Optional:
#   SIM_EXTRA_LD_LIBRARY_PATH extra libraries (libGLU, the glvnd EGL loader) if the system lacks them; optional
#   PLANNER_ENV_SCRIPT        a script the planner service sources first (sets CUROBO_OVERLAY, cuRobo's overlay); optional
set -uo pipefail
: "${MODEL:?a model (hf dir)}" "${OUT:?results directory}" "${EVAL:?the eval config, configs/eval/robolab.json}"
NAME=$(basename "$MODEL")
R=${ROBOLAB_ROOT:?RoboLab checkout (required)}
: "${ROBOLAB_ENV:?RoboLab Isaac Sim environment (required)}" "${ROBOLAB_CACHE:?a writable cache directory (required)}"
: "${HARNESS_PYTHON:?the harness Python (required)}"
E=$ROBOLAB_ENV
# the PRIME checkout: ROOT, else this script's, else (sbatch copies the script) the git checkout sbatch was run from
ROOT=${ROOT:-$(cd "$(dirname "$0")/../.." && pwd -P)}
[ -f "$ROOT/benchmark_envs/factory.py" ] || ROOT=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null)
[ -f "$ROOT/benchmark_envs/robolab.py" ] || { echo "ROOT=${ROOT:-} is not a PRIME worktree with the RoboLab backend; set ROOT"; exit 1; }
source "$ROOT/scripts/deployment/launch.sh" || exit 1
prime_prepare_paths ROOT OUT MODEL HARNESS_PYTHON PLANNER_ENV_SCRIPT R E ROBOLAB_CACHE || exit 1
JOB=${SLURM_JOB_ID:-local_$$}
RESTART=${SLURM_RESTART_COUNT:-0}
O=$OUT/$NAME
mkdir -p "$O/logs"
case $EVAL in /*) ;; *) [ -f "$EVAL" ] || EVAL=$ROOT/$EVAL ;; esac
VARS=$(cd "$ROOT" && PYTHONPATH=$ROOT "$HARNESS_PYTHON" -m benchmark_envs.eval_config prepare "$EVAL" --out-dir "$O") \
  || { echo "eval config $EVAL"; exit 1; }
eval "$VARS"
CONFIG=$EVAL_AGENT_CONFIG GPU_UTIL=$EVAL_GPU_UTIL NUM_RUNS=$EVAL_NUM_RUNS
GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
[ ${#GPUS[@]} -gt 0 ] || GPUS=(0)
# vLLM on the first GPU; the simulator on the second, or (one GPU) on the first, which keeps 1 - GPU_UTIL of its
# memory for it
LLM_GPU=${GPUS[0]} SIM_GPU=${GPUS[1]:-${GPUS[0]}}
LOCAL=$(mktemp -d "${TMPDIR:-/tmp}/robolab_sweep_$JOB.XXXXXX") || exit 1
trap 'rm -rf "$LOCAL"' EXIT
QUEUE=$LOCAL/queue
read -ra TASK_LIST <<< "$EVAL_TASKS"
# the task queue: listed tasks with fewer than NUM_RUNS results
"$HARNESS_PYTHON" - "$O" "$NUM_RUNS" "${TASK_LIST[@]}" > "$QUEUE" <<'PY' || { echo "task queue"; exit 1; }
import json, sys
from pathlib import Path
out, runs, tasks = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
done = {}
for path in out.glob("sim*/episode_results.jsonl"):
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            done.setdefault(row["env_name"], set()).add(int(row.get("run", 0)))
for task in tasks:
    if not set(range(runs)) <= done.get(task, set()):
        print(task)
PY
[ -s "$QUEUE" ] || { echo "nothing to do"; exit 0; }

VLLM_PORT=$(prime_find_port $((18000 + RANDOM % 2000))) || exit 1
PIDS=()
SIM=
cleanup() {
    if [[ -n ${SIM:-} ]]; then kill -TERM -- "-$SIM" 2>/dev/null; fi
    if (( ${#PIDS[@]} )); then
        kill "${PIDS[@]}" 2>/dev/null
        sleep 3
        kill -9 "${PIDS[@]}" 2>/dev/null
    fi
    rm -rf "$LOCAL"
}
trap cleanup EXIT
trap 'exit 143' TERM

# vLLM with the config's server settings, one sequence at a time (the one simulator)
CMD=$(cd "$ROOT" && PYTHONPATH=$ROOT "$HARNESS_PYTHON" - <<PY
import shlex, importlib.util
from agent_runtime.config import load_config
spec = importlib.util.spec_from_file_location('serve_vllm', '$ROOT/scripts/deployment/serve_vllm.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
config = load_config('$CONFIG')
c = mod.command(config, model_path='$MODEL', vllm_bin='$(dirname "$HARNESS_PYTHON")/vllm', host='127.0.0.1', port=$VLLM_PORT,
                gpu_memory_utilization=$GPU_UTIL, max_num_seqs=1)
print(shlex.join(c + ['--tensor-parallel-size', '1', '--enable-prefix-caching', '--mm-processor-cache-gb', '0', '--limit-mm-per-prompt', '{"image":200}']))
PY
) || exit 1
( export PATH=$(dirname "$HARNESS_PYTHON"):$PATH HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
  export CUDA_VISIBLE_DEVICES=$LLM_GPU
  eval "exec $CMD" ) > "$O/logs/vllm_${JOB}_r$RESTART.log" 2>&1 &
VLLM=$!
PIDS+=($VLLM)

mkdir -p -m 700 "$LOCAL/planner"
( [ -n "$PLANNER_ENV_SCRIPT" ] && [ -f "$PLANNER_ENV_SCRIPT" ] && source "$PLANNER_ENV_SCRIPT" > /dev/null 2>&1
  export CUDA_VISIBLE_DEVICES=$SIM_GPU OMP_NUM_THREADS=2
  export PYTHONPATH=$ROOT${CUROBO_OVERLAY:+:$CUROBO_OVERLAY}
  cd "$ROOT" && exec "$HARNESS_PYTHON" -u -m agent_runtime.motion.planner_service serve --socket-dir "$LOCAL/planner" --index 0
) > "$O/logs/planner_${JOB}_r$RESTART.log" 2>&1 &
PLANNER=$!
PIDS+=($PLANNER)

for i in $(seq 1 360); do
  curl -sf http://127.0.0.1:$VLLM_PORT/health > /dev/null && break
  kill -0 $VLLM 2>/dev/null || break
  sleep 5
done
curl -sf http://127.0.0.1:$VLLM_PORT/health > /dev/null || { echo "vLLM not ready"; tail -40 "$O/logs/vllm_${JOB}_r$RESTART.log"; exit 1; }
echo "vLLM ready $(date -u +%T)"

export PATH=$E/bin:$PATH PYTHONNOUSERSITE=1
export ROBOLAB_ENV=$E
export XDG_CACHE_HOME=$ROBOLAB_CACHE/xdg WARP_CACHE_PATH=$ROBOLAB_CACHE/warp60
if [[ -n $SIM_EXTRA_LD_LIBRARY_PATH ]]; then
  export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$SIM_EXTRA_LD_LIBRARY_PATH
fi
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export PRIME_WORKER_PYTHON=$HARNESS_PYTHON ROBOLAB_ROOT=$R
# cuRobo's robot configs as the planner service finds them (its environment script and PYTHONPATH)
CUROBO=$( ( [ -n "$PLANNER_ENV_SCRIPT" ] && [ -f "$PLANNER_ENV_SCRIPT" ] && source "$PLANNER_ENV_SCRIPT" > /dev/null 2>&1
            PYTHONPATH=${CUROBO_OVERLAY:-} "$HARNESS_PYTHON" -c \
  "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('curobo').origin).parent / 'content/configs/robot')" ) ) \
  || { echo "no cuRobo in HARNESS_PYTHON with PLANNER_ENV_SCRIPT"; exit 1; }
export PRIME_CUROBO_ROBOT_CONFIGS=$CUROBO
NOUPLOAD="--/crashreporter/enabled=false --/crashreporter/alwaysUpload=false --/crashreporter/url=''"
cd "$R" || exit 1
# the simulator registers the whole task list and takes its tasks from the queue (run.py --task-queue).
# A simulator killed by a PhysX blow-up has its task requeued and is relaunched, at most PHYS_RELAUNCHES times.
PHYS_ERR="Found zero norm quaternions"
PHYS_RELAUNCHES=5
set -m
( n=0
  while :; do
    if [ $n -eq 0 ]; then log=$O/logs/sim0_${JOB}_r$RESTART.log; else log=$O/logs/sim0a${n}_${JOB}_r$RESTART.log; fi
    ( export CUDA_VISIBLE_DEVICES=$SIM_GPU PRIME_PLANNER_SOCKET_DIR=$LOCAL/planner
      exec python -u "$ROOT/integrations/robolab/run.py" --headless --task "${TASK_LIST[@]}" \
        --task-queue "$QUEUE" --num-envs 1 --num-runs "$NUM_RUNS" --output-folder-name "$O/sim0" \
        --config "$CONFIG" --model-url http://127.0.0.1:$VLLM_PORT/v1 \
        --video-mode none --kit_args "$NOUPLOAD" ) 2>&1 \
      | grep -a --line-buffered -v "omni.graph.tools\|\[Info\]\|it/s\]\|StreamingHDF5" > "$log" &
    pipe=$!
    # the error skips app.close(), so a simulator still alive 60 s later is killed
    while kill -0 $pipe 2>/dev/null; do
      if grep -aq "$PHYS_ERR" "$log" 2>/dev/null; then
        sleep 60; pkill -9 -f -- "--output-folder-name $O/sim0 --config" 2>/dev/null; break; fi
      sleep 20
    done
    wait "$pipe"
    status=$?
    if ! grep -aq "$PHYS_ERR" "$log"; then exit "$status"; fi
    [ $n -lt $PHYS_RELAUNCHES ] || exit 1
    task=$(grep -ao "\[prime\] task [A-Za-z0-9_]*" "$log" | tail -1 | awk '{print $3}')
    [ -n "$task" ] && flock "$QUEUE.lock" sh -c "echo '$task' >> '$QUEUE'"
    n=$((n + 1))
    echo "PHYSICS: sim0 $(date -u +%T) physics blow-up in $log; task ${task:-?} requeued, relaunch $n"
  done ) &
SIM=$!
set +m
# cancel the job on any other traceback or if the planner service or vLLM dies; report tasks ended by a failed model request
( reported=0
  while sleep 20; do
    bad=$(grep -la "Traceback (most recent call last)" "$O"/logs/sim*_${JOB}_r$RESTART.log 2>/dev/null \
          | xargs -r grep -La "$PHYS_ERR" | head -1)
    if [ -n "$bad" ]; then
      echo "MONITOR: traceback in $bad, cancelling $JOB"
      sleep 20; prime_cancel_job; exit; fi
    kill -0 $PLANNER 2>/dev/null || { echo "MONITOR: the planner service died, cancelling $JOB"; prime_cancel_job; exit; }
    kill -0 $VLLM 2>/dev/null || { echo "MONITOR: vLLM died, cancelling $JOB"; prime_cancel_job; exit; }
    n=$(cat "$O"/logs/sim*_${JOB}_r$RESTART.log 2>/dev/null | grep -ac "\[prime\] INFRA_ERROR task ")
    [ "$n" -gt "$reported" ] && { echo "MONITOR: $n task(s) ended on a failed model request so far (left for a rerun)"; reported=$n; }
  done ) &
PIDS+=($!)
wait "$SIM" || exit $?
unset SIM
echo "simulator done $(date -u +%T)"
