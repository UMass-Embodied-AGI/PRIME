from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import secrets
import threading
import time
import traceback
from multiprocessing.connection import Client, Listener
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from agent_runtime.motion.curobo import CuroboTcpPlanner, TcpPlan, TcpPlanningError, _cache_value
from agent_runtime.protocol import InfrastructureFailure

SUFFIX = " No motion was executed."  # TcpPlanningError appends it to every message
AUTHKEY_FILE = "authkey"


def plain(value):
    """Numpy values as plain Python: client and service may run numpy versions whose pickles are incompatible."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if hasattr(value, "tolist") and type(value).__module__.startswith("numpy"):
        return value.tolist()
    return value


def authkey(socket_dir: str | Path, create: bool = False) -> bytes:
    path = Path(socket_dir) / AUTHKEY_FILE
    if create and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}")
        temporary.write_bytes(secrets.token_bytes(32))
        os.chmod(temporary, 0o600)
        try:
            os.link(temporary, path)  # first writer wins: every service on the machine shares one key
        except FileExistsError:
            pass
        temporary.unlink()
    return path.read_bytes()


def planner_spec(session, model) -> dict[str, Any]:
    robot, interface = session.robot, session.interface
    return {
        "model": model,
        "seed": session.config.seed,
        "control_economy": session.config.control_economy,
        "control_dt": session.control_dt,
        "position_tolerance": interface.position_tolerance,
        "rotation_tolerance": interface.rotation_tolerance,
        "joint_names": list(robot.joint_names),
        "limits": {name: list(map(float, bounds)) for name, bounds in robot.limits.items()},
    }


def session_view(spec: dict[str, Any]) -> SimpleNamespace:
    model = spec["model"]
    robot = SimpleNamespace(planner_model=lambda: model, joint_names=spec["joint_names"], limits=spec["limits"])
    return SimpleNamespace(robot=robot, config=SimpleNamespace(seed=spec["seed"], control_economy=spec["control_economy"]),
                           control_dt=spec["control_dt"],
                           interface=SimpleNamespace(position_tolerance=spec["position_tolerance"],
                                                     rotation_tolerance=spec["rotation_tolerance"]),
                           cleanup_hooks=[])


def spec_key(spec: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(_cache_value(spec), sort_keys=True).encode()).hexdigest()


class PlannerService:
    def __init__(self, cache_size: int = 8) -> None:
        self.cache: collections.OrderedDict[str, Any] = collections.OrderedDict()
        self.cache_size = cache_size
        self.lock = threading.Lock()

    def planner(self, spec: dict[str, Any]):
        key = spec_key(spec)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        planner = CuroboTcpPlanner(session_view(spec))
        self.cache[key] = planner
        while len(self.cache) > self.cache_size:
            _, evicted = self.cache.popitem(last=False)
            evicted.close()
        return planner

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        if op == "ping":
            return {"ok": True, "pid": os.getpid()}
        if op not in ("plan", "ik"):
            return {"ok": False, "fatal": f"unknown op {op!r}"}
        args = request["args"]
        with self.lock:
            try:
                planner = self.planner(request["planner"])
                if op == "ik":
                    results = planner.reachable(np.asarray(args["positions"], float),
                                                np.asarray(args["quaternions"], float), state=args["state"],
                                                limits=args["limits"])
                else:
                    plan = planner.plan(np.asarray(args["position"], float), np.asarray(args["quaternion"], float),
                                        state=args["state"], limits=args["limits"], step_budget=args["step_budget"],
                                        recover_start=args["recover_start"])
            except TcpPlanningError as error:
                message = str(error)
                message = message[:-len(SUFFIX)] if message.endswith(SUFFIX) else message
                return plain({"ok": False, "error": message, "reason": error.reason, "details": error.details})
            except Exception:
                return {"ok": False, "fatal": traceback.format_exc()}
        if op == "ik":
            return plain({"ok": True, "results": results})
        return plain({"ok": True, "joints": plan.joints, "complete": plan.complete, "details": plan.details})

    def serve(self, address: str, key: bytes) -> None:
        if os.path.exists(address):
            os.unlink(address)
        with Listener(address, family="AF_UNIX", authkey=key) as listener:
            print(f"planner service {os.getpid()} listening on {address}", flush=True)
            while True:
                try:
                    connection = listener.accept()
                except Exception as error:  # a client that failed the handshake
                    print(f"accept failed: {error!r}", flush=True)
                    continue
                threading.Thread(target=self._connection, args=(connection,), daemon=True).start()

    def _connection(self, connection) -> None:
        with connection:
            while True:
                try:
                    request = connection.recv()
                except (EOFError, OSError):
                    return
                connection.send(self.handle(request))


class RemoteTcpPlanner:
    """CuroboTcpPlanner's interface over a planner service."""

    CONNECT_TIMEOUT_S = 600.0  # a simulator may come up before the services

    def __init__(self, session, socket_dir: str | Path) -> None:
        self.session = session
        self.socket_dir = Path(socket_dir)
        self.connection = None

    def close(self) -> None:
        if self.connection is not None:
            try:
                self.connection.close()
            finally:
                self.connection = None

    def _connect(self) -> None:
        deadline = time.monotonic() + self.CONNECT_TIMEOUT_S
        while True:
            sockets = sorted(glob.glob(str(self.socket_dir / "planner_*.sock")))
            random.shuffle(sockets)
            for address in sockets:
                try:
                    self.connection = Client(address, family="AF_UNIX", authkey=authkey(self.socket_dir))
                    return
                except (OSError, EOFError, FileNotFoundError):
                    continue
            if time.monotonic() > deadline:
                raise InfrastructureFailure(f"no cuRobo planner service reachable in {self.socket_dir}")
            time.sleep(5.0)

    def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(2):  # a service that went away: once more on another
            if self.connection is None:
                self._connect()
            try:
                self.connection.send(request)
                return self.connection.recv()
            except (EOFError, OSError, BrokenPipeError):
                self.close()
                if attempt:
                    raise
        raise AssertionError("unreachable")

    def _request(self, op: str, args: dict[str, Any]) -> dict[str, Any]:
        """Planning failures raise TcpPlanningError, anything else InfrastructureFailure."""
        spec = planner_spec(self.session, self.session.robot.planner_model())
        reply = self._call(plain({"op": op, "planner": spec, "args": args}))
        if reply.get("ok"):
            return reply
        if "error" in reply:
            raise TcpPlanningError(reply["error"], reply.get("reason", "tcp_path_unavailable"), reply.get("details"))
        raise InfrastructureFailure(f"cuRobo planner service failed: {reply.get('fatal')}")

    def plan(self, position, quaternion, *, state, limits, step_budget, recover_start=True):
        reply = self._request("plan", {"position": np.asarray(position, float),
                                       "quaternion": np.asarray(quaternion, float), "state": state,
                                       "limits": dict(limits), "step_budget": int(step_budget),
                                       "recover_start": bool(recover_start)})
        return TcpPlan(np.asarray(reply["joints"], float), bool(reply["complete"]), reply["details"])

    def reachable(self, positions, quaternions, *, state, limits):
        reply = self._request("ik", {"positions": np.asarray(positions, float),
                                     "quaternions": np.asarray(quaternions, float), "state": state,
                                     "limits": dict(limits)})
        return reply["results"]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run one planner process (its GPU: CUDA_VISIBLE_DEVICES)")
    serve.add_argument("--socket-dir", required=True)
    serve.add_argument("--index", type=int, required=True)
    serve.add_argument("--cache-size", type=int, default=8)
    ping = sub.add_parser("ping", help="check every service of a socket dir")
    ping.add_argument("--socket-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "serve":
        key = authkey(args.socket_dir, create=True)
        PlannerService(args.cache_size).serve(str(Path(args.socket_dir) / f"planner_{args.index}.sock"), key)
    else:
        for address in sorted(glob.glob(str(Path(args.socket_dir) / "planner_*.sock"))):
            with Client(address, family="AF_UNIX", authkey=authkey(args.socket_dir)) as connection:
                connection.send({"op": "ping"})
                print(address, connection.recv(), flush=True)


if __name__ == "__main__":
    main()
