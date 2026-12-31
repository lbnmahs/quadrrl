#!/usr/bin/env python3
"""Train and evaluate the velocity benchmark. Finished work is skipped, so rerun the same command to resume.

    python run_benchmark.py all                                      # every run in run_manifest.json
    python run_benchmark.py train --conditions go2_flat --seeds 42   # one policy
    python run_benchmark.py evaluate --conditions go2_flat
    python run_benchmark.py list

Run it with the Isaac Lab Python. Output goes to logs/velocity_benchmark/ unless --runs-dir is given.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MANIFEST = json.loads((HERE / "run_manifest.json").read_text())


def log(runs_dir, event, **fields):
    record = dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), event=event, **fields)
    with open(runs_dir / "ledger.jsonl", "a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(record, flush=True)


def run_dirs(args, run):
    return sorted((args.runs_dir / "logs/rsl_rl" / run["experiment"]).glob(f"*_seed{run['seed']}"))


def last_checkpoint(run_dir):
    return max((int(re.findall(r"model_(\d+)", p.name)[0]) for p in run_dir.glob("model_*.pt")), default=-1)


def final_checkpoint(args, run):
    """Newest final checkpoint of a run, or None. train.py can exit 0 after an error, so this file is the test."""
    found = [d / f"model_{args.max_iterations - 1}.pt" for d in run_dirs(args, run)]
    return next((p for p in reversed(found) if p.exists()), None)


def environment():
    path = os.pathsep.join(filter(None, [str(REPO / "source/quadrrl"), os.environ.get("PYTHONPATH")]))
    return dict(os.environ, PYTHONPATH=path)


def train_once(args, run, attempt):
    cmd = [sys.executable, str(REPO / "scripts/reinforcement_learning/rsl_rl/train.py"), f"--task={run['task']}",
           f"--num_envs={args.num_envs}", f"--seed={run['seed']}", f"--run_name=seed{run['seed']}",
           f"--experiment_name={run['experiment']}", "--headless", "--logger=tensorboard"]
    iterations = args.max_iterations
    partial = [d for d in run_dirs(args, run) if 0 < last_checkpoint(d) < args.max_iterations - 1]
    if partial:
        done = last_checkpoint(partial[-1])
        iterations -= done
        cmd += ["--resume", f"--load_run={partial[-1].name}", f"--checkpoint=model_{done}.pt"]
    cmd.append(f"--max_iterations={iterations}")
    out = args.runs_dir / "stdout" / f"{run['run_id']}_a{attempt}.log"
    out.parent.mkdir(exist_ok=True)
    log(args.runs_dir, "start", run_id=run["run_id"], attempt=attempt, resumed_from=partial[-1].name if partial else None)
    start = time.time()
    with open(out, "w") as handle:
        code = subprocess.run(cmd, cwd=args.runs_dir, env=environment(), stdout=handle, stderr=subprocess.STDOUT).returncode
    return code, round(time.time() - start, 1), out


def train(args, runs):
    """Train each run, retrying once from its last checkpoint. Returns the runs that did not finish."""
    for run in runs:
        for attempt in (1, 2):
            if final_checkpoint(args, run):
                break
            code, seconds, out = train_once(args, run, attempt)
            checkpoint = final_checkpoint(args, run)
            if checkpoint:
                log(args.runs_dir, "complete", run_id=run["run_id"], attempt=attempt, wall_s=seconds,
                    run_dir=str(checkpoint.parent.relative_to(args.runs_dir)),
                    sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            else:
                log(args.runs_dir, "failed", run_id=run["run_id"], attempt=attempt, wall_s=seconds, exit_code=code,
                    log=str(out))
    return [run["run_id"] for run in runs if not final_checkpoint(args, run)]


def evaluate(args, runs):
    """Evaluate finished runs, one simulator process per task. Returns the runs without an evaluation."""
    out = args.runs_dir / "eval"
    out.mkdir(exist_ok=True)
    jobs = defaultdict(list)
    for run in runs:
        checkpoint = final_checkpoint(args, run)
        if checkpoint and not (out / f"{run['run_id']}.csv").exists():
            # both B2 flat arms are evaluated in the same environment
            jobs[run["task"].replace("-EffortScaled", "")].append(f"--policy={run['run_id']}={checkpoint}")
    for task, policies in jobs.items():
        log_file = out / f"{task}.{int(time.time())}.log"
        print(f"Evaluating {len(policies)} policies on {task}", flush=True)
        with open(log_file, "w") as handle:
            subprocess.run([sys.executable, str(HERE / "evaluate.py"), "--headless", f"--task={task}", f"--out={out}",
                            *policies], env=environment(), stdout=handle, stderr=subprocess.STDOUT)
        print("\n".join(ln for ln in log_file.read_text(errors="ignore").splitlines() if ln.startswith("[EVAL]")))
    return [run["run_id"] for run in runs if not (out / f"{run['run_id']}.csv").exists()]


def main():
    conditions = list(dict.fromkeys(run["condition"] for run in MANIFEST["runs"]))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["train", "evaluate", "all", "list"])
    parser.add_argument("--conditions", nargs="+", choices=conditions, default=conditions, metavar="NAME")
    parser.add_argument("--seeds", nargs="+", type=int, help="default: every seed in the manifest")
    parser.add_argument("--num_envs", type=int, default=MANIFEST["num_envs"])
    parser.add_argument("--max_iterations", type=int, default=MANIFEST["max_iterations"])
    parser.add_argument("--runs-dir", type=Path, default=REPO / "logs/velocity_benchmark")
    args = parser.parse_args()
    args.runs_dir = args.runs_dir.resolve()
    runs = [r for r in MANIFEST["runs"] if r["condition"] in args.conditions and (not args.seeds or r["seed"] in args.seeds)]
    if not runs:
        parser.error("no run in run_manifest.json matches --conditions and --seeds")
    if args.action == "list":
        for run in runs:
            print(f"{run['run_id']:32s} {run['task']:52s} {'trained' if final_checkpoint(args, run) else '-'}")
        return
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    missing = train(args, runs) if args.action != "evaluate" else []
    if args.action != "train":
        missing = evaluate(args, runs)
    if missing:
        sys.exit(f"Not finished: {missing}. See {args.runs_dir / 'stdout'} and {args.runs_dir / 'eval'}.")
    print("Done.")


if __name__ == "__main__":
    main()
