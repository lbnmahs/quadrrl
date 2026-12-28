#!/usr/bin/env python3
"""Serial, resumable training runner. State lives in $AIRC_RUNS/ledger.jsonl.

Re-running skips runs whose final checkpoint is verified. Create $AIRC_RUNS/PAUSE to hold before the
next run. Will not start a run on battery. A failed run is resumed once from its last checkpoint.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = Path(os.environ["AIRC_RUNS"])
PY = os.environ.get("AIRC_PYTHON", sys.executable)
M = json.loads((HERE / "run_manifest.json").read_text())
FINAL = M["final_iteration"]


def log(event, **kw):
    rec = dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), event=event, **kw)
    with open(RUNS / "ledger.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(rec, flush=True)


def dirs(run):
    return sorted((RUNS / "logs/rsl_rl" / run["experiment"]).glob(f"*_seed{run['seed']}"))


def last_ckpt(d):
    its = [int(re.findall(r"model_(\d+)", p.name)[0]) for p in d.glob("model_*.pt")]
    return max(its, default=-1)


def finished(run):
    return next((d for d in dirs(run) if (d / f"model_{FINAL}.pt").exists()), None)


def on_ac():
    f = [p for p in Path("/sys/class/power_supply").glob("*/online") if p.parent.name.startswith(("A", "a"))]
    return not f or any(p.read_text().strip() == "1" for p in f)


def hold():
    said = None
    while True:
        why = "PAUSE file" if (RUNS / "PAUSE").exists() else (None if on_ac() else "on battery")
        if why is None:
            return
        if why != said:
            log("waiting", reason=why)
            said = why
        time.sleep(20)


def train(run, attempt, resume_from=None):
    cmd = [PY, str(REPO / "scripts/reinforcement_learning/rsl_rl/train.py"), f"--task={run['task']}",
           f"--num_envs={M['num_envs']}", f"--seed={run['seed']}", f"--run_name=seed{run['seed']}",
           f"--experiment_name={run['experiment']}", "--headless", "--logger=tensorboard"]
    n = M["max_iterations"]
    if resume_from is not None:
        it = last_ckpt(resume_from)
        n -= it
        cmd += ["--resume", f"--load_run={resume_from.name}", f"--checkpoint=model_{it}.pt"]
    cmd.append(f"--max_iterations={n}")
    env = dict(os.environ, PYTHONPATH=str(REPO / "source/quadrrl"), OMNI_KIT_ACCEPT_EULA="YES")
    out = RUNS / "stdout" / f"{run['run_id']}_a{attempt}.log"
    out.parent.mkdir(exist_ok=True)
    log("start", run_id=run["run_id"], attempt=attempt, resumed_from=resume_from and resume_from.name, cmd=cmd[1:])
    t = time.time()
    with open(out, "w") as f:
        code = subprocess.run(cmd, cwd=RUNS, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    return code, time.time() - t


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    for run in M["runs"]:
        if finished(run):
            continue
        for attempt in (1, 2):
            hold()
            partial = [d for d in dirs(run) if last_ckpt(d) > 0]
            code, secs = train(run, attempt, partial[-1] if partial else None)
            d = finished(run)
            if d:
                ck = d / f"model_{FINAL}.pt"
                log("complete", run_id=run["run_id"], attempt=attempt, wall_s=round(secs, 1),
                    run_dir=str(d.relative_to(RUNS)), sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
                break
            log("failed", run_id=run["run_id"], attempt=attempt, wall_s=round(secs, 1), exit_code=code)
    log("campaign_end", missing=[r["run_id"] for r in M["runs"] if not finished(r)])


if __name__ == "__main__":
    main()
