from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2  # noqa: F401  before Isaac Lab, as RoboLab's runners import it
from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[2]  # the PRIME checkout

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True, help="PRIME agent config")
parser.add_argument("--model-url", default=None, help="OpenAI-compatible endpoint (default: the config's)")
parser.add_argument("--task-queue", required=True,
                    help="a file of tasks, one per line (needs --output-folder-name): the next task is taken when the "
                         "previous one ends, until the file is empty (episodes.take_task). --task lists the tasks to "
                         "register, a superset")
AppLauncher.add_app_launcher_args(parser)
from robolab.eval.runner import add_common_eval_args  # noqa: E402  (argparse only; no Isaac imports)

add_common_eval_args(parser)
args, _ = parser.parse_known_args()
args.enable_cameras = True


def _benchmark_options():
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))  # appended: RoboLab's packages keep precedence
    from agent_runtime.config import load_config
    from benchmark_envs.factory import validate_config
    args.instruction_type = validate_config(load_config(args.config).benchmark).instruction_type


_benchmark_options()
app = AppLauncher(args).app

for path in (ROOT, ROOT / "integrations/robolab"):
    if str(path) not in sys.path:
        sys.path.append(str(path))  # appended: RoboLab's packages keep precedence

import robolab.constants  # noqa: E402
from robolab.eval.runner import run_evaluation  # noqa: E402

import episodes  # noqa: E402
import registration  # noqa: E402

robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = args.enable_subtask  # as RoboLab's policy runners set them
robolab.constants.RECORD_IMAGE_DATA = False
robolab.constants.VERBOSE = False
robolab.constants.DEBUG = False
registration.register(args.task)


def episode_runner(env, env_cfg, episode, client, **options):
    return episodes.prime_episode(env, env_cfg, episode, config_path=args.config, model_url=args.model_url,
                                     **options)


# the agent episode queries no RoboLab policy client; run_evaluation accepts None (it only closes a client it has)
episodes.evaluate(run_evaluation, args, args.task_queue, policy="prime_agent",
                  client_factory=lambda _args: None, episode_runner=episode_runner)
app.close()
