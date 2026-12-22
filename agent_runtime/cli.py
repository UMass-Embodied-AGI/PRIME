from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
import importlib
import os
from pathlib import Path

from .config import load_config
from .protocol import dumps


def make_sim_env(config, embodiments):
    from sim_envs import load_environment, make_env

    environment = load_environment(config.environment)
    if environment.robot != config.robot:
        raise ValueError(f"environment {config.environment!r} declares robot {environment.robot!r}, "
                         f"the config {config.robot!r}")
    env = make_env(config.task, environment=config.environment, seed=config.seed,
                   image_size=tuple(config.image_size), physics_steps_per_action=config.physics_steps_per_action)
    return env, embodiments.create(config.embodiment, env)


def run_episode(config, output):
    from .embodiments import EmbodimentRegistry
    from .run_logger import RunLogger
    from .model import ChatModel
    from .runner import Runner
    from .session import Session
    from .tools.python_exec import PythonExecTool

    embodiments = EmbodimentRegistry()
    for entry in config.plugins.get("embodiments", []):  # from the config file only, never from model output
        module, function = entry.split(":", 1)
        getattr(importlib.import_module(module), function)(embodiments)
    model = ChatModel(config.model)
    logger = RunLogger(output, config)
    env = robot = session = None
    try:
        if config.benchmark is not None:
            from benchmark_envs.factory import create
            env, robot, config = create(config)
            logger.write_json('config.json', config.to_dict())
        else:
            env, robot = make_sim_env(config, embodiments)
        session = Session(env, config, robot, logger=logger)
        # move_tcp plans on a cuRobo planner service (motion/planner_service.py), for a simulator process without
        # cuRobo of its own
        from .motion.planner_service import RemoteTcpPlanner
        session._curobo_tcp_planner = RemoteTcpPlanner(session, os.environ["PRIME_PLANNER_SOCKET_DIR"])
        session.cleanup_hooks.append(session._curobo_tcp_planner.close)
        runner = Runner(session, model, PythonExecTool(session))
        try:
            summary = runner.run()
        finally:
            logger.write_json("summary.json", runner.summary())
        return summary
    except Exception as error:
        logger.record("error", {"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        with ExitStack() as cleanup:  # last registered runs first; each runs even if an earlier one raises
            if env is not None:
                cleanup.callback(env.close)
            if robot is not None and hasattr(robot, "close"):
                cleanup.callback(robot.close)
            if session is not None:
                cleanup.callback(session.close)
            cleanup.callback(logger.close)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task", help="Override the config's task")
    parser.add_argument("--seed", type=int, help="Override the config's seed")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-base-url", help="Override the model server URL")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.task:
        config = replace(config, task=args.task)
    if args.seed is not None:
        config = replace(config, seed=args.seed)
    if args.model_base_url:
        config = replace(config, model=replace(config.model, base_url=args.model_base_url))
    summary = run_episode(config, args.output_dir)
    print(dumps(summary))
    return 1 if summary["status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
