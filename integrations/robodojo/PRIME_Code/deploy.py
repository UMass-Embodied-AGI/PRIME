"""PRIME_Code inside RoboDojo's simulator process: eval_one_episode(TASK_ENV, model_client) runs one PRIME
episode (agent_runtime.cli.run_episode) on the RoboDojo episode; outputs under PRIME_RD_OUT/<task>_<time>/.

Environment: PRIME_RD_CONFIG (agent config, required), PRIME_RD_MODEL_URL (model endpoint),
PRIME_PLANNER_SOCKET_DIR (cuRobo planner service), PRIME_WORKER_PYTHON (model-code worker),
PRIME_RD_LAYOUTS (optional comma-separated layout ids; other layouts end at once, failed).

RoboDojo's success flag is the outcome; an episode the agent leaves before RoboDojo ends it is marked failed. A failed
model request is recorded in outcome.json (error, infra_error) and not re-raised, so the simulator goes on to its next
layout; any other exception is recorded and re-raised.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # the PRIME checkout this policy directory belongs to
STEP_LIMIT_SCALE = 16  # episode step limit = RoboDojo's native step_lim x STEP_LIMIT_SCALE


def _prime_imports():
    # appended, so RoboDojo's own top-level packages (env, task, utils, ...) keep precedence
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))


def _end_failed(task_env):
    if not task_env.is_episode_end():
        for env_idx in task_env.get_running_env_idx_list():
            task_env.success[env_idx] = False
            task_env.end_flag[env_idx] = True


def _layout(task_env):
    seeds = getattr(task_env, "env_seeds", None) or [None]
    return None if seeds[0] is None else int(seeds[0])


def _config(task_env):
    from agent_runtime.config import load_config
    config = load_config(os.environ["PRIME_RD_CONFIG"])
    if os.environ.get("PRIME_RD_MODEL_URL"):
        config = replace(config, model=replace(config.model, base_url=os.environ["PRIME_RD_MODEL_URL"]))
    # cuRobo's random seed: the RoboDojo layout id, so a rerun of a layout plans the same
    return replace(config, seed=_layout(task_env) or 0)


def agent(task_env, out):
    _prime_imports()
    os.environ.setdefault("PRIME_RD_WORK", str(out / "work"))
    from agent_runtime.cli import run_episode
    from benchmark_envs.robodojo import attach
    attach(task_env)
    config = _config(task_env)
    # the native limit is kept on the task object, which persists across layouts
    native = getattr(task_env, "_prime_native_step_lim", None) or int(task_env.step_lim)
    task_env._prime_native_step_lim = native
    task_env.step_lim = native * STEP_LIMIT_SCALE
    outcome = {"task": task_env.task_name, "layout_set": getattr(task_env, "eval_seed", None), "layout": _layout(task_env)}
    from agent_runtime.model import ModelRequestError
    try:
        outcome["prime_summary"] = run_episode(config, out / "run")
    except ModelRequestError as error:  # not an outcome: the episode is rerun
        outcome["error"] = f"{type(error).__name__}: {error}"
        outcome["infra_error"] = error.infra_error
        print(f"[PRIME_Code] INFRA_ERROR layout={outcome['layout']}: {error}; rerun on requeue", flush=True)
    except BaseException as error:
        outcome["error"] = f"{type(error).__name__}: {error}"
        if getattr(error, "infra_error", None) is not None:  # agent_runtime's ToolInfraError
            outcome["infra_error"] = error.infra_error
        raise
    finally:
        _end_failed(task_env)
        outcome["robodojo_success"] = bool(task_env.success[0])
        (out / "outcome.json").write_text(json.dumps(outcome, indent=1, default=str))
        print(f"[PRIME_Code] episode layout={outcome['layout']} robodojo_success={outcome['robodojo_success']} "
              f"prime={(outcome.get('prime_summary') or {}).get('status')}/"
              f"{(outcome.get('prime_summary') or {}).get('reason')} error={outcome.get('error')} "
              f"-> {out / 'outcome.json'}", flush=True)


def eval_one_episode(TASK_ENV, model_client):
    out = Path(os.environ.get("PRIME_RD_OUT", "prime_rd_out")) / f"{TASK_ENV.task_name}_{int(time.time())}"
    out.mkdir(parents=True, exist_ok=True)
    layouts = os.environ.get("PRIME_RD_LAYOUTS")
    if layouts and _layout(TASK_ENV) not in {int(x) for x in layouts.split(",")}:
        print(f"[PRIME_Code] layout {_layout(TASK_ENV)} not in PRIME_RD_LAYOUTS={layouts}: skipped", flush=True)
        out.rmdir()
        _end_failed(TASK_ENV)
        return
    return agent(TASK_ENV, out)
