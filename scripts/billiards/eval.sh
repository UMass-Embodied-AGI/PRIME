#!/usr/bin/env bash
# Billiards evaluation on one GPU; rerunning into the same OUT resumes.
#   MODEL=<hf checkpoint dir> OUT=<results dir> bash scripts/billiards/eval.sh
# Required:
#   HARNESS_PYTHON            Python with vLLM, MuJoCo and this repository's requirements
# Optional:
#   PLANNER_ENV_SCRIPT        sourced before the services (may set CUROBO_OVERLAY); optional
#   MESA_DIR                  Mesa build providing libEGL.so.1 when the system has no EGL loader; optional
#   BILLIARDS_EPISODE        one episode name for a smoke test (default all)
#   BILLIARDS_EVAL            eval config (default configs/eval/billiards.json)
#   PORT                      vLLM port (default 18000)
set -uo pipefail
: "${MODEL:?hf checkpoint dir}" "${OUT:?results dir}" "${HARNESS_PYTHON:?the harness Python}"
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
source "$ROOT/scripts/deployment/launch.sh" || exit 1
prime_prepare_paths ROOT OUT MODEL HARNESS_PYTHON PLANNER_ENV_SCRIPT MESA_DIR || exit 1
BILLIARDS_EVAL=${BILLIARDS_EVAL:-$ROOT/configs/eval/billiards.json}
mkdir -p "$OUT/runs" "$OUT/logs"
CONFIG=$OUT/agent_config.json
read -r EPISODES CONC GPU_UTIL < <(python3 - "$BILLIARDS_EVAL" "$CONFIG" "${BILLIARDS_EPISODE:-}" <<'PY'
import json, os, sys
path = sys.argv[1]; c = json.load(open(path)); base = os.path.dirname(os.path.abspath(path))
json.dump(c['agent'], open(sys.argv[2], 'w'), indent=1)
episodes = os.path.join(base, c['episodes'])
if sys.argv[3]:
    with open(episodes) as source:
        selected = [line for line in source if line.strip() and json.loads(line)['name'] == sys.argv[3]]
    if len(selected) != 1:
        sys.exit(f'Expected one episode named {sys.argv[3]} in {episodes}')
    episodes = os.path.join(os.path.dirname(sys.argv[2]), 'selected.jsonl')
    with open(episodes, 'w') as target:
        target.write(selected[0].rstrip() + '\n')
print(episodes, int(c['concurrent_episodes']), float(c['gpu_util']))
PY
) && [ -n "$GPU_UTIL" ] || { echo "cannot read $BILLIARDS_EVAL"; exit 1; }
PORT=${PORT:-18000}
GPU=${CUDA_VISIBLE_DEVICES:-0}; GPU=${GPU%%,*}
cp "$BILLIARDS_EVAL" "$OUT/eval_config.json"
LOCAL=$(mktemp -d "${TMPDIR:-/tmp}/billiards_eval.XXXXXX") || exit 1
mkdir "$LOCAL/planner" || exit 1
[ -n "$PLANNER_ENV_SCRIPT" ] && source "$PLANNER_ENV_SCRIPT" > /dev/null 2>&1
export PYTHONPATH=$ROOT${CUROBO_OVERLAY:+:$CUROBO_OVERLAY} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PATH=$(dirname "$HARNESS_PYTHON"):$PATH VLLM_USE_FLASHINFER_SAMPLER=0
[ -n "$MESA_DIR" ] && export LD_LIBRARY_PATH=$MESA_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
    __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$GPU
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill -- -$p 2>/dev/null; done; sleep 2; rm -rf "$LOCAL"; }
trap cleanup EXIT

CMD=$(cd "$ROOT" && "$HARNESS_PYTHON" - <<PY
import shlex, importlib.util
from agent_runtime.config import load_config
spec = importlib.util.spec_from_file_location('serve_vllm', '$ROOT/scripts/deployment/serve_vllm.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
config = load_config('$CONFIG')
c = mod.command(config, model_path='$MODEL', vllm_bin='$(dirname "$HARNESS_PYTHON")/vllm', host='127.0.0.1', port=$PORT,
                gpu_memory_utilization=$GPU_UTIL, max_num_seqs=$((CONC + 2)))
print(shlex.join(c + ['--enable-prefix-caching', '--mm-processor-cache-gb', '0', '--limit-mm-per-prompt', '{"image":200}']))
PY
) || { echo "cannot build the vLLM command from $CONFIG"; exit 1; }
CUDA_VISIBLE_DEVICES=$GPU setsid bash -c "exec $CMD" > "$OUT/logs/vllm.log" 2>&1 & PIDS+=($!)
CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 setsid "$HARNESS_PYTHON" -u -m agent_runtime.motion.planner_service serve \
    --socket-dir "$LOCAL/planner" --index 0 > "$OUT/logs/planner.log" 2>&1 & PIDS+=($!)
for i in $(seq 1 360); do
    curl -sf http://127.0.0.1:$PORT/health > /dev/null && break
    for p in "${PIDS[@]}"; do kill -0 $p 2>/dev/null || { echo "a service exited early"; tail -20 "$OUT"/logs/*.log; exit 1; }; done
    sleep 5
done
curl -sf http://127.0.0.1:$PORT/health > /dev/null || { echo "vLLM not ready"; tail -20 "$OUT/logs/vllm.log"; exit 1; }
"$HARNESS_PYTHON" -m agent_runtime.motion.planner_service ping --socket-dir "$LOCAL/planner" \
    || { echo "planner service not answering"; exit 1; }
echo "services ready $(date +%T)"

run_one() {   # <episode json line>
    local name task seed d
    read -r name task seed < <(python3 -c "import json,sys; e=json.loads(sys.argv[1]); print(e['name'], e['task'], e['seed'])" "$1")
    d=$OUT/runs/$name
    [ -s "$d/summary.json" ] && return
    rm -rf "$d"; mkdir -p "$d"
    ( cd "$ROOT" && CUDA_VISIBLE_DEVICES=$GPU PRIME_PLANNER_SOCKET_DIR=$LOCAL/planner PRIME_WORKER_PYTHON=$HARNESS_PYTHON \
        "$HARNESS_PYTHON" -m agent_runtime.cli --config "$CONFIG" --task "$task" --seed "$seed" \
        --model-base-url http://127.0.0.1:$PORT/v1 --output-dir "$d/run" ) > "$d/episode.log" 2>&1
    local code=$? result=summary.json
    # a failed model request is not an outcome: kept as infra_error.json, so a rerun with the same OUT retries it
    python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('infra_error') else 1)" \
        "$d/run/summary.json" 2>/dev/null && result=infra_error.json
    cp "$d/run/summary.json" "$d/$result" 2>/dev/null
    rm -rf "$d/run/observation_data"
    echo "$(date +%T) $name exit=$code $(python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print(s.get('status'), s.get('reason'), 'success', s.get('success'))" "$d/$result" 2>/dev/null || echo no-summary)"
}
if [[ -n ${BILLIARDS_EPISODE:-} ]]; then
    run_one "$(cat "$EPISODES")"
    test -s "$OUT/runs/$BILLIARDS_EPISODE/summary.json"
    exit $?
fi
while read -r line; do
    [ -n "$line" ] || continue
    while [ "$(jobs -rp | wc -l)" -ge $((CONC + ${#PIDS[@]})) ]; do sleep 5; done
    run_one "$line" &
done < "$EPISODES"
while [ "$(jobs -rp | wc -l)" -gt ${#PIDS[@]} ]; do sleep 10; done
