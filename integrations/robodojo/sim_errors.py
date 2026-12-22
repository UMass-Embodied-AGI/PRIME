from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

CANCEL = 3
# the crash markers, the one reported as the reason first: RoboDojo's own line, a traceback, the interpreter's fatal
# error (often the consequence of an earlier exception)
CRASH = (re.compile(r"unhandled exception"), re.compile(r"Traceback \(most recent call last\)"),
         re.compile(r"Fatal Python error"))
CLIENT_RC = re.compile(r"^sim\d+ client rc=(-?\d+)\s*$", re.M)
EPISODE_LINE = re.compile(r"\[PRIME_Code\] episode layout=(\d+) .* -> (\S*outcome\.json)\s*$", re.M)


def ledger_path(out):
    return Path(out) / "sim_errors.jsonl"


# written next to the state file by sweep61's cleanup before it stops the simulators
TEARDOWN = "teardown"


@contextmanager
def locked(out):
    with open(Path(out) / "sim_errors.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def read_ledger(out):
    path = ledger_path(out)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def episode_key(entry):
    return entry["task"], int(entry["layout_set"]), int(entry["layout"])


def valid_outcome(text, task, layout):
    """(path, outcome) of the episode's last outcome.json (its last "[PRIME_Code] episode" line); outcome is None
    unless the file exists and belongs to this episode."""
    found = [m for m in EPISODE_LINE.finditer(text) if int(m.group(1)) == int(layout)]
    if not found:
        return None, None
    path = Path(found[-1].group(2))
    try:
        outcome = json.loads(path.read_text())
    except (OSError, ValueError):
        return path, None
    if outcome.get("task") != task or outcome.get("layout") != int(layout):
        return path, None
    return path, outcome


def classify(text, status, task, layout):
    """("ok" | "sim_error" | "not_started", reason, rc, outcome path or None)."""
    path, outcome = valid_outcome(text, task, layout)
    crash = next((m for m in (marker.search(text) for marker in CRASH) if m), None)
    rcs = CLIENT_RC.findall(text)
    rc = int(rcs[-1]) if rcs else None
    if crash:
        return "sim_error", crash.group(0), rc, path
    if "SERVER_START_FAILED" in text:
        return "not_started", "the policy server did not start", rc, path
    if rc is None:
        return "sim_error", f"the episode process ended (status {status}) without the client's exit status", rc, path
    if rc != 0 and outcome is None:
        return "sim_error", f"RoboDojo client rc={rc} without a valid outcome.json", rc, path
    return "ok", "", rc, path


def give_up(out, key, failures, slot, max_attempts):
    task, layout_set, layout = key
    target = Path(out) / f"sim{slot}" / "prime" / f"{task}_s{layout_set}_l{layout}_sim_error" / "outcome.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    outcome = {"task": task, "layout_set": layout_set, "layout": layout,
               "error": f"SimError: given up after {len(failures)} failed attempt(s) in the simulator; "
                        f"last: {failures[-1]['reason']}",
               "sim_error": {"given_up": True, "attempts": len(failures),
                             "max_sim_error_attempts_per_episode": max_attempts, "failures": failures}}
    target.write_text(json.dumps(outcome, indent=1) + "\n")
    return target


def finished(outcome):
    return not outcome.get("error") or bool((outcome.get("sim_error") or {}).get("given_up"))


def build_queue(out, groups, max_attempts, log=sys.stderr):
    """Unfinished episodes of ``groups`` ("task:layout_set:layouts"), in list order. An episode whose ledger already
    holds max_attempts failures is given up here."""
    out = Path(out)
    done = set()
    for path in out.glob("sim*/prime/*/outcome.json"):
        o = json.loads(path.read_text())
        if finished(o):
            done.add((o.get("task"), o.get("layout_set"), o.get("layout")))
    wanted = []
    for group in groups:
        task, seed, spec = group.split(":")
        for part in spec.replace(" ", ",").split(","):
            if part:
                a, _, b = part.partition("-")
                wanted += [(task, int(seed), x) for x in range(int(a), int(b or a) + 1)]
    with locked(out):
        failures = {}
        for entry in read_ledger(out):
            failures.setdefault(episode_key(entry), []).append(entry)
        queue = []
        for item in dict.fromkeys(wanted):
            if item in done:
                continue
            mine = failures.get(item, [])
            if len(mine) >= max_attempts:
                path = give_up(out, item, mine, mine[-1]["slot"], max_attempts)
                print(f"SIM_ERROR {item[0]} s{item[1]} layout {item[2]}: given up after {len(mine)} failed "
                      f"attempt(s) (max_sim_error_attempts_per_episode={max_attempts}) -> {path}", file=log)
                continue
            queue.append(item)
    return queue


def episode_end(args):
    """Classify the ended episode, record a failed attempt and count it against the caps; (exit code, lines)."""
    out = Path(args.out)
    text = Path(args.log).read_text(errors="replace")
    kind, reason, rc, path = classify(text, args.status, args.task, args.layout)
    lines = []
    state_dir = Path(args.state).parent
    if not state_dir.is_dir() or (state_dir / TEARDOWN).exists():
        # the job is ending (its time limit, a cancel): episodes killed by the teardown are not simulator errors;
        # without an outcome they are simply rerun
        if kind not in ("ok", "not_started"):
            lines.append(f"sim{args.slot} {args.task} s{args.layout_set} layout {args.layout} ended by the job's "
                         "teardown, not counted as a simulator error (left for a rerun)")
        return 0, lines
    with locked(out):
        state_path = Path(args.state)
        state = json.loads(state_path.read_text()) if state_path.exists() else {"consecutive": {}, "failed": 0}
        gpu = str(args.gpu)
        if kind == "not_started":
            return 0, lines
        if kind == "ok":
            state["consecutive"][gpu] = 0
            state_path.write_text(json.dumps(state))
            return 0, lines
        moved = None
        if path is not None and path.exists():
            moved = path.with_name("outcome.sim_error.json")
            path.rename(moved)
        entry = {"task": args.task, "layout_set": args.layout_set, "layout": args.layout, "job": args.job,
                 "restart": args.restart, "slot": args.slot, "gpu": args.gpu, "info": args.info, "log": str(args.log),
                 "status": args.status, "rc": rc, "reason": reason, "outcome_moved": str(moved) if moved else None,
                 "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with ledger_path(out).open("a") as ledger:
            ledger.write(json.dumps(entry) + "\n")
        key = episode_key(entry)
        mine = [e for e in read_ledger(out) if episode_key(e) == key]
        if len(mine) >= args.max_attempts:
            final = give_up(out, key, mine, args.slot, args.max_attempts)
            fate = f"given up, final outcome {final}"
        else:
            fate = "left for a rerun"
        lines.append(f"sim{args.slot} SIM_ERROR {args.task} s{args.layout_set} layout {args.layout}: {reason} "
                     f"(attempt {len(mine)}/{args.max_attempts}, {fate}; log {args.log})")
        state["failed"] += 1
        state["consecutive"][gpu] = state["consecutive"].get(gpu, 0) + 1
        state_path.write_text(json.dumps(state))
    if state["consecutive"][gpu] >= args.max_consecutive_per_gpu:
        lines.append(f"SIM_ERROR_CAP: {state['consecutive'][gpu]} consecutive failed episodes on GPU {gpu} "
                     f"(max_consecutive_sim_errors_per_gpu={args.max_consecutive_per_gpu})")
        return CANCEL, lines
    if state["failed"] >= args.max_per_job:
        lines.append(f"SIM_ERROR_CAP: {state['failed']} failed episodes in this job "
                     f"(max_sim_errors_per_job={args.max_per_job})")
        return CANCEL, lines
    return 0, lines


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    queue = sub.add_parser("queue")
    queue.add_argument("--out", required=True)
    queue.add_argument("--max-attempts", type=positive_int, required=True)
    queue.add_argument("groups", nargs="+")
    end = sub.add_parser("episode-end")
    for name in ("out", "state", "log", "job", "info", "task"):
        end.add_argument(f"--{name}", required=True)
    for name in ("status", "restart", "slot", "gpu", "layout-set", "layout"):
        end.add_argument(f"--{name}", type=int, required=True)
    for name in ("max-consecutive-per-gpu", "max-per-job", "max-attempts"):
        end.add_argument(f"--{name}", type=positive_int, required=True)
    args = parser.parse_args(argv)
    if args.command == "queue":
        for item in build_queue(args.out, args.groups, args.max_attempts):
            print(*item)
        return 0
    code, lines = episode_end(args)
    for line in lines:
        print(line, flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
