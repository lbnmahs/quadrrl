# AIRC 2027 revision: how to reproduce

Stack: Isaac Sim 5.1.0, Isaac Lab 2.3.2, RSL-RL 3.0.1, PyTorch 2.7.0+cu128. Analysis: pandas, scipy, seaborn.
See `PROTOCOL.md` for the design and `run_manifest.json` for all 31 runs.

```bash
export AIRC_REPO=<this checkout>  AIRC_RUNS=<output dir>  AIRC_PYTHON=<Isaac Lab python>
export PYTHONPATH=$AIRC_REPO/source/quadrrl
cd $AIRC_RUNS

$AIRC_PYTHON $AIRC_REPO/revision/airc2027/test_effort_scaled.py --headless   # reward checks
python3 $AIRC_REPO/revision/airc2027/run_campaign.py                         # train; rerun to resume
$AIRC_REPO/revision/airc2027/evaluate_all.sh                                 # evaluate finished runs
python3 $AIRC_REPO/revision/airc2027/analyze.py                              # tables, figure, ledger
```

- Status: `ledger.jsonl` (start, complete, failed). `touch $AIRC_RUNS/PAUSE` holds before the next run.
- `train.py` exits 0 even after some errors, so a run counts only when `model_1499.pt` exists.
- Weights and raw logs stay local. `results/run_ledger.csv` lists relative paths and SHA-256 checksums.
