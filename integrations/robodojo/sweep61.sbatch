#!/usr/bin/env bash
#SBATCH -J robodojo-sweep
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 24
#SBATCH --mem=192G
#SBATCH --requeue
# Runs one model on a list of RoboDojo (task, layout set, layout) episodes: PRIME_Code (deploy.py) inside RoboDojo's
# evaluation client (Isaac Sim 6.1), one simulator with one vLLM server and one cuRobo planner service.
#   EVAL=configs/eval/robodojo.json MODEL=<hf dir> OUT=<dir> bash integrations/robodojo/sweep61.sbatch  (or sbatch -o <log> ...)
#
# Outputs under $OUT/<model directory's name>/sim0/prime/ and logs/. Resumable: a rerun skips finished and given-up
# episodes.
#
# Required environment:
#   ROBODOJO_ROOT             RoboDojo's checkout with its Assets/, patched and linked by isaac61/install_env61.sh
#   ROBODOJO_ENV              the Isaac Sim 6.1 environment RoboDojo runs in (its bin/ goes first on PATH)
#   ROBODOJO_CACHE            a writable cache directory (Kit's XDG cache, Warp's kernels)
#   HARNESS_PYTHON            the harness's Python (vLLM, cuRobo planner service, python_exec workers)
# Optional:
#   SIM_EXTRA_LD_LIBRARY_PATH extra libraries (libGLU, the glvnd EGL loader) if the system lacks them; optional
#   PLANNER_ENV_SCRIPT        a script the planner service sources first (sets CUROBO_OVERLAY, cuRobo's overlay); optional
set -uo pipefail
: "${MODEL:?a model (hf dir)}" "${OUT:?results directory}" "${EVAL:?the eval config, configs/eval/robodojo.json}"
NAME=$(basename "$MODEL")
R=${ROBODOJO_ROOT:?RoboDojo checkout (required)}
: "${ROBODOJO_ENV:?RoboDojo Isaac Sim environment (required)}"
: "${ROBODOJO_CACHE:?a writable cache directory (required)}"
: "${HARNESS_PYTHON:?the harness Python (required)}"
E=$ROBODOJO_ENV
# the PRIME checkout: ROOT, else this script's, else (sbatch copies the script) the git checkout sbatch was run from
ROOT=${ROOT:-$(cd "$(dirname "$0")/../.." && pwd -P)}
[ -f "$ROOT/benchmark_envs/factory.py" ] || ROOT=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null)
[ -f "$ROOT/benchmark_envs/robodojo.py" ] || { echo "ROOT=${ROOT:-} is not a PRIME worktree with the RoboDojo backend; set ROOT"; exit 1; }
source "$ROOT/scripts/deployment/launch.sh" || exit 1
prime_prepare_paths ROOT OUT MODEL HARNESS_PYTHON PLANNER_ENV_SCRIPT R E ROBODOJO_CACHE || exit 1
M=$ROOT/integrations/robodojo
JOB=${SLURM_JOB_ID:-local_$$}
RESTART=${SLURM_RESTART_COUNT:-0}
O=$OUT/$NAME
mkdir -p "$O/logs"
case $EVAL in /*) ;; *) [ -f "$EVAL" ] || EVAL=$ROOT/$EVAL ;; esac
VARS=$(cd "$ROOT" && PYTHONPATH=$ROOT "$HARNESS_PYTHON" -m benchmark_envs.eval_config prepare "$EVAL" --out-dir "$O") \
  || { echo "eval config $EVAL"; exit 1; }
eval "$VARS"
CONFIG=$EVAL_AGENT_CONFIG GPU_UTIL=$EVAL_GPU_UTIL PLANNER_CACHE=$EVAL_PLANNER_CACHE_SIZE
MAX_CONSECUTIVE_SIM_ERRORS_PER_GPU=$EVAL_MAX_CONSECUTIVE_SIM_ERRORS_PER_GPU MAX_SIM_ERRORS_PER_JOB=$EVAL_MAX_SIM_ERRORS_PER_JOB
MAX_SIM_ERROR_ATTEMPTS_PER_EPISODE=$EVAL_MAX_SIM_ERROR_ATTEMPTS_PER_EPISODE
GPUS=(${CUDA_VISIBLE_DEVICES//,/ })
[ ${#GPUS[@]} -gt 0 ] || GPUS=(0)
# vLLM on the first GPU; the simulator on the second, or (one GPU) on the first, which keeps 1 - GPU_UTIL of its
# memory for it
LLM_GPU=${GPUS[0]} SIM_GPU=${GPUS[1]:-${GPUS[0]}}
LOCAL=$(mktemp -d "${TMPDIR:-/tmp}/robodojo_sweep_$JOB.XXXXXX") || exit 1
trap 'rm -rf "$LOCAL"' EXIT
QUEUE=$LOCAL/queue

# the unfinished episodes, one "<task> <layout set> <layout>" line each
read -ra GROUPS_RUN <<< "$EVAL_GROUPS"
"$HARNESS_PYTHON" "$M/sim_errors.py" queue --out "$O" --max-attempts "$MAX_SIM_ERROR_ATTEMPTS_PER_EPISODE" \
  "${GROUPS_RUN[@]}" > "$QUEUE" || { echo "episode queue"; exit 1; }
[ -s "$QUEUE" ] || { echo "nothing to do"; exit 0; }
# take the next episode off the queue (its first line, under a lock); prints nothing once the queue is empty
next_episode() { flock "$QUEUE.lock" "$HARNESS_PYTHON" -c '
import sys
lines = open(sys.argv[1]).read().splitlines(True)
if lines:
    open(sys.argv[1], "w").writelines(lines[1:])
    print(lines[0], end="")' "$QUEUE"; }

VLLM_PORT=$(prime_find_port $((18000 + RANDOM % 2000))) || exit 1
PIDS=()
SIM=
# the teardown marker first: episodes the teardown kills are not counted as simulator errors (sim_errors.py)
cleanup() {
    touch "$LOCAL/teardown" 2>/dev/null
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
  cd "$ROOT" && exec "$HARNESS_PYTHON" -u -m agent_runtime.motion.planner_service serve --socket-dir "$LOCAL/planner" \
    --index 0 --cache-size $PLANNER_CACHE
) > "$O/logs/planner_${JOB}_r$RESTART.log" 2>&1 &
PLANNER=$!
PIDS+=($PLANNER)

for i in $(seq 1 360); do
  curl -sf http://127.0.0.1:$VLLM_PORT/health > /dev/null && break
  kill -0 $VLLM 2>/dev/null || break
  sleep 5
done
curl -sf http://127.0.0.1:$VLLM_PORT/health > /dev/null || { echo "vLLM not ready"; tail -40 "$O/logs/vllm_${JOB}_r$RESTART.log"; exit 1; }
kill -0 $VLLM 2>/dev/null || { echo "vLLM exited; port $VLLM_PORT is answered by another process"; exit 1; }
served=$(curl -sf http://127.0.0.1:$VLLM_PORT/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["root"])')
[ "$served" = "$MODEL" ] || { echo "port $VLLM_PORT serves $served, not $MODEL"; exit 1; }
echo "vLLM ready $(date -u +%T) port $VLLM_PORT serving $served"

export PATH=$E/bin:$PATH PYTHONNOUSERSITE=1
export ROBODOJO_ROOT=$R ROBODOJO_ENV=$E
export XDG_CACHE_HOME=$ROBODOJO_CACHE/xdg WARP_CACHE_PATH=$ROBODOJO_CACHE/warp61
if [[ -n $SIM_EXTRA_LD_LIBRARY_PATH ]]; then
  export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$SIM_EXTRA_LD_LIBRARY_PATH
fi
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
NOUPLOAD="--/crashreporter/enabled=false --/crashreporter/alwaysUpload=false --/crashreporter/url=''"
[ "$(readlink -f "$R/XPolicyLab/policy/PRIME_Code")" = "$(readlink -f "$M/PRIME_Code")" ] \
  || { echo "$R is not linked to $M (run isaac61/install_env61.sh with STEPS=link)"; exit 1; }
export PRIME_RD_CONFIG=$CONFIG PRIME_RD_MODEL_URL=http://127.0.0.1:$VLLM_PORT/v1
export PRIME_WORKER_PYTHON=$HARNESS_PYTHON ROBODOJO_MAX_BASH_RETRIES=1
cd "$R" || exit 1
# true when nothing holds the TCP port on 127.0.0.1 or ::1 (the policy server binds localhost, both families)
port_free() {
  "$HARNESS_PYTHON" - "$1" <<'PY'
import socket, sys
port = int(sys.argv[1])
for family, host in ((socket.AF_INET, '127.0.0.1'), (socket.AF_INET6, '::1')):
    s = socket.socket(family, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
    except OSError:
        sys.exit(1)
    finally:
        s.close()
PY
}
# true when the job is being taken down: the teardown marker, or the job no longer RUNNING after a short wait
job_ending() {
  [ -e "$LOCAL/teardown" ] || [ ! -d "$LOCAL" ] && return 0
  [[ -n ${SLURM_JOB_ID:-} ]] && command -v squeue >/dev/null || return 1
  sleep 15
  [ -e "$LOCAL/teardown" ] || [ ! -d "$LOCAL" ] && return 0
  [ "$(squeue -j "$JOB" -h -o %T 2>/dev/null)" != RUNNING ]
}
# an ended episode (info $1, "<task> <seed> <layout>" $2, log $3, its process's exit status $4):
# a simulator error is recorded and skipped (sim_errors.py); a cap reached, or the helper failing, cancels the job
end_episode() {
  local task seed layout msg st
  read -r task seed layout <<< "$2"
  if { [ "$4" != 0 ] || grep -qa "unhandled exception\|Traceback" "$3"; } && job_ending; then
    echo "sim0 $task s$seed layout $layout: ended while the job is being taken down, not recorded (left for a rerun)"
    return 1
  fi
  msg=$("$HARNESS_PYTHON" "$M/sim_errors.py" episode-end --out "$O" --state "$LOCAL/sim_errors_state.json" --log "$3" \
          --status "$4" --job "$JOB" --restart "$RESTART" --slot 0 --gpu "$SIM_GPU" --info "$1" --task "$task" \
          --layout-set "$seed" --layout "$layout" --max-consecutive-per-gpu "$MAX_CONSECUTIVE_SIM_ERRORS_PER_GPU" \
          --max-per-job "$MAX_SIM_ERRORS_PER_JOB" --max-attempts "$MAX_SIM_ERROR_ATTEMPTS_PER_EPISODE")
  st=$?
  [ -z "$msg" ] || echo "$msg"
  case $st in
    0) return 0 ;;
    3) echo "sim0 a simulator-error cap is reached, cancelling $JOB" ;;
    *) echo "sim0 sim_errors.py episode-end failed (status $st) on $3, cancelling $JOB" ;;
  esac
  prime_cancel_job
  return 1
}
# the simulator: RoboDojo eval processes, one episode each, until the queue is empty
run_sim() {
  local n=0 item task seed layout info run_id log manifest every port status
  while item=$(next_episode) && [ -n "$item" ]; do
    read -r task seed layout <<< "$item"
    info=${JOB}r${RESTART}_0_$n
    run_id=${JOB}_r${RESTART}_0_$n
    log=$O/logs/sim0_${JOB}_r${RESTART}_${n}_${task}_s${seed}_l${layout}.log
    # RoboDojo's resume manifest for this run: every layout of the seed directory but this one abandoned
    every=$(ls "$R/Assets/Eval_Layout/RoboDojo/arx_x5/$seed" | grep -E "^${task}_[0-9]+\.json$" \
              | sed -E "s/^${task}_([0-9]+)\.json$/\1/" | sort -n | tr '\n' ' ')
    manifest=$R/eval_result/RoboDojo/$task/PRIME_Code/arx_x5/${seed}_$info/_resume_$run_id.json
    mkdir -p "$(dirname "$manifest")"
    "$HARNESS_PYTHON" - "$manifest" "$run_id" "$task" "$seed" "$info" "$layout" "$every" <<'PY'
import json, sys
path, run_id, task, seed, info, mine, every = sys.argv[1:]
json.dump({"run_id": run_id, "task_name": task, "policy_name": "PRIME_Code", "config_name": "arx_x5",
           "eval_seed": int(seed), "additional_info": info, "success_nums": 0, "fail_nums": 0, "unstable_nums": 0,
           "total_score": 0.0, "completed_layout_ids": [],
           "abandoned_layout_ids": sorted(int(x) for x in every.split() if int(x) != int(mine)),
           "details": {}, "restart_count": 0}, open(path, "w"), indent=1)
PY
    echo "sim0 gpu $SIM_GPU info $info episode $task seed $seed layout $layout $(date -u +%T)"
    ( export CUDA_VISIBLE_DEVICES=$SIM_GPU PRIME_PLANNER_SOCKET_DIR=$LOCAL/planner ROBODOJO_RUN_ID=$run_id
      export PRIME_RD_OUT=$O/sim0/prime PRIME_RD_LAYOUTS=$layout EVAL_NUM=1
      export PYTHONPATH=$R:$R/XPolicyLab
      # pick a free port for the policy server
      up=0
      for attempt in 1 2 3 4 5; do
        port=$((20000 + RANDOM % 20000))
        port_free $port || { echo "sim0 port $port in use, choosing another"; continue; }
        python -m client_server.ws --config-path XPolicyLab/policy/PRIME_Code/deploy.yml --port $port \
          >> "$O/logs/server0_${JOB}_r${RESTART}_$n.log" 2>&1 &
        server=$!
        for _ in $(seq 60); do
          kill -0 $server 2>/dev/null || break
          if (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; then sleep 2; kill -0 $server 2>/dev/null && up=1; break; fi
          sleep 1
        done
        [ $up = 1 ] && break
        echo "sim0 policy server did not start on port $port (attempt $attempt), choosing another"
        kill $server 2>/dev/null; wait $server 2>/dev/null
      done
      if [ $up != 1 ]; then
        echo "sim0 SERVER_START_FAILED: no policy server after 5 ports, episode $task layout $layout left for a rerun"
        exit 0
      fi
      echo "sim0 policy server on port $port"
      bash scripts/eval_policy.sh --root_dir "$R" --task_name "$task" --env_cfg_type arx_x5_prime \
        --device_id $SIM_GPU --policy_name PRIME_Code --port $port --seed "$seed" --additional_info "$info" \
        --kit_args " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera $NOUPLOAD"
      rc=$?
      kill $server 2>/dev/null
      echo "sim0 client rc=$rc"
    ) 2>&1 | grep -a --line-buffered -v "omni.graph.tools\|\[Info\]\|step: " > "$log"
    status=${PIPESTATUS[0]}
    n=$((n + 1))
    end_episode "$info" "$item" "$log" $status || return 1
  done
  echo "sim0 queue empty after $n episode(s) $(date -u +%T)"
}
set -m
run_sim &
SIM=$!
set +m
# cancel the job if the planner service or vLLM dies; report episodes ended by a failed model request
( reported=0
  while sleep 20; do
    kill -0 $PLANNER 2>/dev/null || { job_ending && exit; echo "MONITOR: the planner service died, cancelling $JOB"; prime_cancel_job; exit; }
    kill -0 $VLLM 2>/dev/null || { job_ending && exit; echo "MONITOR: vLLM died, cancelling $JOB"; prime_cancel_job; exit; }
    n=$(cat "$O"/logs/sim*_${JOB}_r${RESTART}_*.log 2>/dev/null | grep -ac "\[PRIME_Code\] INFRA_ERROR layout=")
    [ "$n" -gt "$reported" ] && { echo "MONITOR: $n episode(s) ended on a failed model request so far (left for a rerun)"; reported=$n; }
  done ) &
PIDS+=($!)
wait "$SIM" || exit $?
unset SIM
echo "simulator done $(date -u +%T)"
