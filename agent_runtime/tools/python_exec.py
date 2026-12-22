import base64
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from PIL import Image

from ..motion.curobo import MAX_REACHABILITY_POSES
from ..protocol import ToolResult
from .geometry import export_eef, robot_state
from .prompts import (FINISH_DESCRIPTION, FINISH_REASON_DESCRIPTION, GRIPPER_FEEDBACK, PYTHON_DESCRIPTION, WORKFLOW,
                      interface_briefing)
from .robot import RobotActions
from .snapshots import ObservedSnapshots

WORKER_DIR = Path(__file__).resolve().parents[1] / "worker"
MAX_CODE_CHARS = 100000


def _object_schema(properties, required):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


class PythonWorker:
    """The worker process (worker/worker.py) and its file protocol: call_NNNN/{code.py,request.json} in, result.json
    out, robot requests in call_NNNN/rpc. One process serves the whole episode, so variables persist between calls;
    a call that runs out of time kills it, and the next call starts a fresh one."""

    def __init__(self, session, *, timeout_seconds, serve, environment):
        """serve(folder) answers the running call's robot requests and returns the seconds spent on them, which do not
        count toward timeout_seconds."""
        self.session, self.timeout_seconds, self.serve = session, timeout_seconds, serve
        self.environment = dict(environment)
        self.root = session.logger.directory.resolve() / "analysis"
        self.exports = session.logger.directory.resolve() / "observation_data"
        self.root.mkdir(exist_ok=True)
        self.exports.mkdir(exist_ok=True)
        self.snapshots = ObservedSnapshots(session, self.exports)
        self.calls, self.process = 0, None

    def close(self):
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait()
            self.process = None

    def start(self):
        # Model code runs in this process's Python unless PRIME_WORKER_PYTHON names another (a simulator whose own
        # Python differs from the one model code should run in).
        python = os.environ.get("PRIME_WORKER_PYTHON") or sys.executable
        environment = {"PATH": str(Path(python).parent) + ":/usr/bin:/bin", "HOME": str(self.root),
                       "TMPDIR": str(self.root), "MPLCONFIGDIR": str(self.root / "mpl"), "OPENBLAS_NUM_THREADS": "1",
                       "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0", **self.environment,
                       "PRIME_FIRST_CALL": str(self.calls)}  # a restarted worker starts at this call
        with (self.root / "worker.log").open("w") as log:
            self.process = subprocess.Popen(
                [python, "-I", str(WORKER_DIR / "worker.py"), str(self.root), str(self.exports),
                 str(WORKER_DIR / "robot_api.py")],
                env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def execute(self, code):
        session = self.session
        if not isinstance(code, str) or len(code) > MAX_CODE_CHARS:
            raise ValueError(f"code must be a Python string of at most {MAX_CODE_CHARS} characters")
        observation = session.observe()
        identity = observation.data["observation_id"]
        self.calls += 1
        folder = self.root / f"call_{self.calls:04d}"
        folder.mkdir()
        (folder / "code.py").write_text(code)
        temporary = folder / "request.tmp"
        temporary.write_text(json.dumps({"observation_id": identity}))
        temporary.replace(folder / "request.json")
        if self.process is None:
            self.start()
        started, served = time.monotonic(), 0.0
        while (not (folder / "result.json").exists() and self.process.poll() is None
               and time.monotonic() - started - served < self.timeout_seconds and session.clock() < session.deadline):
            served += self.serve(folder)
            time.sleep(.02)
        if (folder / "result.json").exists():
            details = json.loads((folder / "result.json").read_text())
            ok = details.pop("ok")
            reason = "completed" if ok else "python_error"
        else:
            timeout = self.process.poll() is None
            details = {"stdout": "", "stderr": (self.root / "worker.log").read_text()[-12000:], "images": [],
                       "timeout": timeout}
            ok, reason = False, "python_timeout" if timeout else "python_worker_error"
            self.close()
            if timeout and session.clock() < session.deadline:
                details["runtime_restarted"] = True  # only this call fails; the next one starts a fresh worker
            else:
                session.finish("error", reason)
        images = self.shown_images(details.pop("images", []))
        details.update({"observation_id": identity, "elapsed_seconds": time.monotonic() - started,
                        "analysis_images": images,
                        "persistent_runtime": not details.get("runtime_restarted", False)})
        session.logger.record("python_analysis", {"code": code, **details})
        return ToolResult(ok, reason, session.observe(), details=details)

    def shown_images(self, paths):
        images = []
        for name in paths:
            path = Path(name).resolve()
            # a file the model code removed is skipped, not an OSError (which would count as infrastructure)
            if not path.is_relative_to(self.root) or not path.is_file() or path.stat().st_size > 8 * 1024 ** 2:
                continue
            with Image.open(path) as image:
                image.thumbnail((1024, 1024))
                stream = io.BytesIO()
                image.convert("RGB").save(stream, format="PNG")
                images.append("data:image/png;base64," + base64.b64encode(stream.getvalue()).decode())
        return images


class PythonExecTool:
    common_briefing = {"gripper_feedback": GRIPPER_FEEDBACK}
    workflow = WORKFLOW

    def __init__(self, session):
        robot, config = session.robot, session.config.code
        if not hasattr(robot, "capture_depth"):
            raise ValueError("python_exec requires registered depth cameras")
        if "gripper_width" not in robot.joint_names:
            raise ValueError("python_exec requires a parallel gripper")
        self.session, self.config = session, config
        self.arms = getattr(robot, "arms", None)
        self.worker = PythonWorker(session, timeout_seconds=config.python_timeout_seconds,
                                   serve=lambda folder: self.robot.serve(folder),
                                   environment=self.worker_environment())
        if self.arms:
            # get_eef_geometry(arm=...): each arm's end-effector colliders
            for side in self.arms:
                folder = self.worker.exports / f"eef_{side}"
                folder.mkdir(exist_ok=True)
                with robot.viewing(side):
                    export_eef(session, folder)
        session.observation_hooks.append(self.on_observation)
        session.cleanup_hooks.append(self.worker.close)
        self.robot = RobotActions(session)
        self.tools = {"python_exec": self.python_exec, "finish": self.finish}
        self.python_briefing = interface_briefing(
            observation_briefing=session.observation_briefing, timeout_seconds=config.python_timeout_seconds,
            stdout_limit=config.stdout_limit_chars, depth=config.depth,
            camera_cloud=session.config.observation_cameras[0] if config.depth else None,
            arms=self.arms, default_arm=getattr(robot, "default_arm", None),
            reachability_limit=MAX_REACHABILITY_POSES if config.reachability_api else None,
            move_tcp_speed=session.interface.max_translation_speed if config.move_tcp_speed else None)

    def worker_environment(self):
        environment = {"PRIME_BLOCKED_MODULES": "open3d"}
        if self.config.reachability_api:
            environment["PRIME_REACHABILITY"] = "1"
        if self.config.move_tcp_speed:
            environment["PRIME_MOVE_TCP_SPEED"] = "1"
        if self.arms:
            environment["PRIME_ARMS"] = ",".join(self.arms)
        if self.config.depth:
            environment["PRIME_CAMERA_CLOUD"] = "1"
        return environment

    def on_observation(self, observation):
        session, robot = self.session, self.session.robot
        robots = observation.data.get("robots")
        if robots:
            for side in list(robots):
                with robot.viewing(side):
                    robots[side] = robot_state(session, robots[side])
            with robot.viewing(robot.default_arm):
                observation.data["robot"] = robot_state(session, observation.data["robot"])
        else:
            observation.data["robot"] = robot_state(session, observation.data["robot"])
        observation.data["observation_id"] = f"obs_{session.control_steps:06d}"
        self.worker.snapshots.save(observation)
        return observation

    def schemas(self):
        return [
            {"type": "function", "function": {"name": "python_exec", "description": PYTHON_DESCRIPTION,
                                              "parameters": _object_schema({"code": {"type": "string"}}, ("code",))}},
            {"type": "function", "function": {"name": "finish", "description": FINISH_DESCRIPTION,
                                              "parameters": _object_schema({"reason": {
                                                  "type": "string", "description": FINISH_REASON_DESCRIPTION}},
                                                  ("reason",))}},
        ]

    def briefings(self):
        return {"python_exec": {"briefing": self.python_briefing}}

    def dispatch(self, call):
        """A ValueError is the model's invalid call (the runner reports it)."""
        session = self.session
        if session.status != "running":
            return session.result(session.control_steps)
        if call.name not in self.tools:
            raise ValueError(f"Unknown tool: {call.name}")
        parameters = next(s["function"]["parameters"] for s in self.schemas() if s["function"]["name"] == call.name)
        unknown = set(call.arguments) - set(parameters["properties"])
        missing = set(parameters["required"]) - set(call.arguments)
        if unknown or missing:
            raise ValueError(f"Invalid arguments: unknown={sorted(unknown)}, missing={sorted(missing)}")
        return self.tools[call.name](**call.arguments)

    def python_exec(self, code):
        session = self.session
        began, reward = session.control_steps, session.reward_total
        self.robot.records = []
        result = self.worker.execute(code)
        result.control_steps_executed = session.control_steps - began
        result.reward = session.reward_total - reward
        if self.robot.records:
            result.details["actions"] = list(self.robot.records)
        limit = self.config.stdout_limit_chars
        if len(result.details.get("stdout") or "") > limit:
            result.details["stdout"] = result.details["stdout"][:limit]
            result.details["stdout_truncated"] = True
        return result

    def finish(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a nonempty string")
        self.session.finish("agent_finished", "model_finish_tool")
        return ToolResult(True, "agent_finished", self.session.observe(), details={"parameters": {"reason": reason}})
