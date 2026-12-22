"""RoboLab episode function for run.py (run_evaluation's ``episode_runner``) and the per-step loop the PRIME
environment drives.

prime_episode does what robolab.eval.episode.run_episode does around its policy loop (resets, HDF5 recording,
results), so RoboLab's summarize_run records the episode as for its own policies.

After the agent stops, the last targets are held for POST_AGENT_SETTLE_STEPS, then the episode is ended through
RoboLab's time-out term. An episode cut short by a failed model request is re-raised; evaluate leaves that task without
a result, so a rerun runs it again.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
POST_AGENT_SETTLE_STEPS = 30  # 2 s at RoboLab's 15 Hz


def joint_positions(env, names=ARM_JOINTS):
    from robolab.core.utils.isaaclab_compat import as_torch
    robot = env.scene["robot"]
    order = [list(robot.data.joint_names).index(n) for n in names]
    return as_torch(robot.data.joint_pos)[0, order].detach().cpu().numpy().astype(float)


class StepLoop:
    """RoboLab's per-step bookkeeping (run_episode's loop body) around env.step, for env 0 of a one-env RobolabEnv."""

    def __init__(self, env, obs):
        if env.num_envs != 1:
            raise ValueError("PRIME drives one RoboLab environment per process (--num-envs 1)")
        self.env, self.obs = env, obs
        self.steps = 0
        self.action_dim = int(env.action_manager.total_action_dim)
        self.last_action = np.r_[joint_positions(env), 0.0]

    @property
    def ended(self):
        return bool(self.env.all_terminated)

    def step(self, action):
        """``action``: 7 arm joint targets and a gripper command (> 0.5 closes)."""
        import torch
        import omni.kit.app
        import omni.timeline
        if self.ended:
            raise RuntimeError("RoboLab episode already ended")
        action = np.asarray(action, float).reshape(-1)
        if action.shape != (self.action_dim,) or not np.isfinite(action).all():
            raise ValueError(f"RoboLab action must be {self.action_dim} finite numbers")
        timeline, kit = omni.timeline.get_timeline_interface(), omni.kit.app.get_app()
        while not timeline.is_playing():
            kit.update()
        self.obs, _, _, _, _ = self.env.step(torch.tensor(action[None], device=self.env.device, dtype=torch.float32))
        self.last_action = action
        self.steps += 1
        return self.obs

    def settle_then_end(self, steps):
        """Hold the last targets for ``steps`` control steps (unless RoboLab ends the episode first), then end it
        at the next step through RoboLab's own time-out term."""
        for _ in range(steps):
            if self.ended:
                return
            self.step(self.last_action)
        if self.ended:
            return
        # time_out fires when episode_length_buf >= ceil(episode_length_s / step_dt): one more step reaches it
        self.env.cfg.episode_length_s = (int(self.env.episode_length_buf[0]) + 0.5) * self.env.step_dt
        self.step(self.last_action)
        if not self.ended:
            raise RuntimeError("RoboLab did not end the episode at the shortened time limit")


def run_agent(loop, out, *, instruction, config_path, model_url):
    from dataclasses import replace
    from agent_runtime.cli import run_episode
    from agent_runtime.config import load_config
    from benchmark_envs.robolab import attach
    os.environ.setdefault("PRIME_RL_WORK", str(out / "work"))
    attach(loop, instruction)
    config = load_config(config_path)
    if model_url:
        config = replace(config, model=replace(config.model, base_url=model_url))
    summary = run_episode(config, out / "run")
    print(f"[prime] episode {summary.get('status')}/{summary.get('reason')} control_steps={loop.steps}",
          flush=True)


def prime_episode(env, env_cfg, episode, *, config_path, model_url=None, enable_gt_state=False, **_):
    from robolab.constants import get_output_dir
    from robolab.core.task.instruction import TrackedInstructionFields, instruction_text
    if enable_gt_state:
        raise ValueError("PRIME never receives RoboLab's ground-truth state (--enable-gt-state)")
    # the task's limit, kept on the env (it persists across episodes): settle_then_end shortens the live one
    length_s = getattr(env, "_prime_episode_length_s", None)
    if length_s is None:
        length_s = env._prime_episode_length_s = float(env.cfg.episode_length_s)
    env.cfg.episode_length_s = length_s
    obs, _ = env.reset()
    obs, _ = env.reset()  # as run_episode
    instruction = TrackedInstructionFields(env_cfg.instruction)
    if env.recorder_manager is not None and hasattr(env.recorder_manager, "set_hdf5_file"):
        env.recorder_manager.set_hdf5_file(f"run_{episode}.hdf5")
        env.recorder_manager.set_episode_index(0, env_ids=[0])
    loop = StepLoop(env, obs)
    # a new directory per attempt: a requeued or resumed evaluation reruns an unfinished episode from its start
    out = Path(get_output_dir()) / "prime" / f"run_{episode}_{time.strftime('%Y%m%dT%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)
    run_agent(loop, out, instruction=instruction_text(instruction), config_path=config_path, model_url=model_url)
    loop.settle_then_end(POST_AGENT_SETTLE_STEPS)
    results = env.get_env_results()
    for result in results:
        result["instruction_fields"] = instruction.instruction_fields
        result["instruction_fields_used"] = instruction.instruction_fields_used
    return results, None, None


def take_task(queue):
    import fcntl
    with open(f"{queue}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lines = [line.strip() for line in Path(queue).read_text().splitlines() if line.strip()]
        if not lines:
            return None
        Path(queue).write_text("".join(f"{line}\n" for line in lines[1:]))
        return lines[0]


def evaluate(run_evaluation, args, task_queue, **options):
    """Run run_evaluation one task at a time, from ``task_queue`` (args.task lists the registered tasks). A task ended
    by a failed model request gets no result, so RoboLab's resume reruns it; returns those tasks."""
    from agent_runtime.model import ModelRequestError
    tasks = list(args.task or [])
    if args.output_folder_name is None:
        raise ValueError("a task queue needs --output-folder-name")
    skipped = []
    try:
        for task in iter(lambda: take_task(task_queue), None):
            if task not in tasks:
                raise ValueError(f"task {task} from the queue was not registered (run.py --task)")
            print(f"[prime] task {task}", flush=True)
            args.task = [task]
            try:
                run_evaluation(args, **options)
            except ModelRequestError as error:
                print(f"[prime] INFRA_ERROR task {task}: {error}; no result recorded, it runs again on resume",
                      flush=True)
                skipped.append(task)
    finally:
        args.task = tasks
    if skipped:
        print(f"[prime] INFRA_ERROR {len(skipped)} task(s) left without a result: {' '.join(skipped)}", flush=True)
    return skipped
