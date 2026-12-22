from __future__ import annotations

import argparse
import dataclasses
import json
import shlex
import sys
from pathlib import Path

from agent_runtime.config import ExperimentConfig
from benchmark_envs.factory import BACKENDS, validate_config

BLOCKS = ("agent", "benchmark", "episodes", "resources")
RESOURCES = {"gpu_util": float}
BACKEND_RESOURCES = {"libero": {"max_sessions_per_vllm_gpu": int, "sims_per_gpu": int}, "robolab": {},
                     "robodojo": {"planner_cache_size": int, "max_consecutive_sim_errors_per_gpu": int,
                                  "max_sim_errors_per_job": int, "max_sim_error_attempts_per_episode": int}}
# benchmark fields an episode list supplies (one value per episode), so the eval file's benchmark block has the rest
EPISODE_FIELDS = {"libero": ("suite", "task_id", "init_state_index"), "robolab": (), "robodojo": ()}
# benchmark_jsonl: {"name", "benchmark": {episode fields}} per line (scripts/benchmarks/eval_benchmark.sbatch);
# task_list: one RoboLab task name per line (integrations/robolab/sweep60.sbatch);
# layout_jsonl: {"name", "task", "layout_set", "layout"} per line (integrations/robodojo/sweep61.sbatch)
FORMATS = {"libero": "benchmark_jsonl", "robolab": "task_list", "robodojo": "layout_jsonl"}


class EvalConfigError(ValueError):
    pass


def _exact_keys(block, required, where):
    if not isinstance(block, dict):
        raise EvalConfigError(f"{where} must be an object")
    missing = [k for k in required if k not in block]
    unknown = sorted(set(block) - set(required))
    if missing:
        raise EvalConfigError(f"{where} is missing {', '.join(missing)} (every field must be set explicitly)")
    if unknown:
        raise EvalConfigError(f"{where} has unknown fields {', '.join(unknown)}")


def benchmark_fields(backend):
    return ("backend",) + tuple(f.name for f in dataclasses.fields(BACKENDS[backend])
                                if f.name not in EPISODE_FIELDS[backend])


def read_episodes(path, backend, benchmark):
    fmt, text = FORMATS[backend], Path(path).read_text()
    if fmt == "task_list":
        entries = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
        names = entries
    else:
        entries = []
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise EvalConfigError(f"{path}:{number}: {error}") from error
        names = []
        for number, entry in enumerate(entries, 1):
            where = f"{path} entry {number}"
            if fmt == "benchmark_jsonl":
                if set(entry) != {"name", "benchmark"} or not isinstance(entry["benchmark"], dict):
                    raise EvalConfigError(f"{where}: needs exactly name and benchmark")
                extra = set(entry["benchmark"]) - set(EPISODE_FIELDS[backend])
                if extra:
                    raise EvalConfigError(f"{where}: {', '.join(sorted(extra))} are not per-episode fields")
                validate_config({**benchmark, **entry["benchmark"]})
            else:
                if set(entry) != {"name", "task", "layout_set", "layout"}:
                    raise EvalConfigError(f"{where}: needs exactly name, task, layout_set and layout")
                if (not isinstance(entry["task"], str) or any(type(entry[k]) is not int or entry[k] < 0
                                                              for k in ("layout_set", "layout"))):
                    raise EvalConfigError(f"{where}: task is a name, layout_set and layout nonnegative integers")
            names.append(entry["name"])
    if not entries:
        raise EvalConfigError(f"{path}: no episodes")
    if len(set(names)) != len(names):
        raise EvalConfigError(f"{path}: episode names are not unique")
    return entries


@dataclasses.dataclass
class EvalConfig:
    path: Path
    backend: str
    agent: ExperimentConfig
    benchmark: dict
    resources: dict
    episodes_file: Path
    episodes: list


def load_eval_config(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    _exact_keys(data, BLOCKS, path.name)

    agent = data["agent"]
    if not isinstance(agent, dict) or "benchmark" in agent or "extends" in agent:
        raise EvalConfigError(f"{path.name}: agent is a complete agent config without benchmark "
                              "(the eval file's own block) or extends")

    benchmark = data["benchmark"]
    backend = benchmark.get("backend") if isinstance(benchmark, dict) else None
    if backend not in BACKENDS:
        raise EvalConfigError(f"{path.name}: benchmark.backend must be one of {', '.join(BACKENDS)}")
    _exact_keys(benchmark, benchmark_fields(backend), f"{path.name}: benchmark")
    validate_config(benchmark)

    resources = data["resources"]
    kinds = {**RESOURCES, **BACKEND_RESOURCES[backend]}
    _exact_keys(resources, tuple(kinds), f"{path.name}: resources")
    for name, kind in kinds.items():
        value = resources[name]
        ok = (type(value) is int and value >= 1) if kind is int else (
            type(value) in (int, float) and 0 < value < 1)
        if not ok:
            raise EvalConfigError(f"{path.name}: resources.{name} must be "
                                  + ("a positive integer" if kind is int else "a fraction in (0, 1)"))

    episodes = data["episodes"]
    _exact_keys(episodes, ("file",), f"{path.name}: episodes")
    episodes_file = (path.parent / episodes["file"]).resolve()
    if not episodes_file.is_file():
        raise EvalConfigError(f"{path.name}: episodes.file {episodes_file} does not exist")
    entries = read_episodes(episodes_file, backend, benchmark)

    try:
        config = ExperimentConfig.from_dict({**agent, "benchmark": benchmark})
    except (TypeError, ValueError) as error:
        raise EvalConfigError(f"{path.name}: agent config: {error}") from error
    return EvalConfig(path=path, backend=backend, agent=config, benchmark=benchmark, resources=resources,
                      episodes_file=episodes_file, episodes=entries)


def _shell(evaluation, agent_config, episodes_copy):
    b, r = evaluation.benchmark, evaluation.resources
    values = {"EVAL_AGENT_CONFIG": str(agent_config), "EVAL_EPISODES": str(episodes_copy),
              "EVAL_GPU_UTIL": r["gpu_util"]}
    if evaluation.backend == "libero":
        values.update(EVAL_MAX_SESSIONS_PER_VLLM_GPU=r["max_sessions_per_vllm_gpu"], EVAL_SIMS_PER_GPU=r["sims_per_gpu"])
    if evaluation.backend == "robolab":
        values.update(EVAL_NUM_RUNS=b["num_runs"], EVAL_TASKS=" ".join(evaluation.episodes))
    if evaluation.backend == "robodojo":
        values.update(EVAL_PLANNER_CACHE_SIZE=r["planner_cache_size"],
                      EVAL_MAX_CONSECUTIVE_SIM_ERRORS_PER_GPU=r["max_consecutive_sim_errors_per_gpu"],
                      EVAL_MAX_SIM_ERRORS_PER_JOB=r["max_sim_errors_per_job"],
                      EVAL_MAX_SIM_ERROR_ATTEMPTS_PER_EPISODE=r["max_sim_error_attempts_per_episode"])
        groups = {}
        for entry in evaluation.episodes:
            groups.setdefault(f"{entry['task']}:{entry['layout_set']}", []).append(str(entry["layout"]))
        values["EVAL_GROUPS"] = " ".join(f"{g}:{','.join(v)}" for g, v in groups.items())
    return "\n".join(f"{k}={shlex.quote(str(v))}" for k, v in values.items())


def prepare(evaluation, out_dir):
    """A requeue whose resolved setting differs from the recorded one fails."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"resolved": {"agent": evaluation.agent.to_dict(), "benchmark": evaluation.benchmark,
                           "resources": evaluation.resources, "episodes": {"file": str(evaluation.episodes_file)}}}
    target = out_dir / "effective_config.json"
    if target.exists() and json.loads(target.read_text()).get("resolved") != record["resolved"]:
        raise EvalConfigError(f"{target} records another setting than {evaluation.path.name} resolves to now; "
                              "use a new OUT")
    agent_config = out_dir / "agent_config.json"
    agent_config.write_text(json.dumps(evaluation.agent.to_dict(), indent=1) + "\n")
    episodes_copy = out_dir / ("episodes" + evaluation.episodes_file.suffix)
    episodes_copy.write_bytes(evaluation.episodes_file.read_bytes())
    target.write_text(json.dumps(record, indent=1, default=str) + "\n")
    return agent_config, episodes_copy


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="write effective_config.json and agent_config.json; print shell variables")
    prep.add_argument("path")
    prep.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    evaluation = load_eval_config(args.path)
    agent_config, episodes_copy = prepare(evaluation, args.out_dir)
    print(_shell(evaluation, agent_config, episodes_copy))
    return 0


if __name__ == "__main__":
    sys.exit(main())
