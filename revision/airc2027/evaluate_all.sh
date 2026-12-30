#!/usr/bin/env bash
# Evaluate every completed final checkpoint in run_manifest.json. Skips policies already evaluated.
set -uo pipefail
: "${AIRC_RUNS:?}" "${AIRC_REPO:?}" "${AIRC_PYTHON:?}"
OUT="$AIRC_RUNS/eval"; mkdir -p "$OUT"
python3 - "$AIRC_REPO/revision/airc2027/run_manifest.json" "$AIRC_RUNS" "$OUT" <<'PY' > "$OUT/jobs.txt"
import glob, json, os, sys
from collections import defaultdict
m, runs, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
jobs = defaultdict(list)
for r in m["runs"]:
    ck = sorted(glob.glob(f"{runs}/logs/rsl_rl/{r['experiment']}/*_seed{r['seed']}/model_{m['final_iteration']}.pt"))
    if not ck:
        print("MISSING", r["run_id"], file=sys.stderr)
    elif not os.path.exists(f"{out}/{r['run_id']}.csv"):
        # both B2 flat arms are evaluated in the same control environment
        jobs[r["task"].replace("-EffortScaled", "")].append(f"{r['run_id']}={ck[-1]}")
for t, ps in jobs.items():
    print(t, *[f"--policy {p}" for p in ps])
PY
while read -r task policies; do
  echo "== $task"
  # shellcheck disable=SC2086
  "$AIRC_PYTHON" "$AIRC_REPO/revision/airc2027/evaluate.py" --headless --task "$task" --out "$OUT" $policies \
    > "$OUT/$task.$(date +%s).log" 2>&1 < /dev/null
  grep -h '^\[EVAL\]' "$(ls -t "$OUT/$task".*.log | head -1)"
done < "$OUT/jobs.txt"
