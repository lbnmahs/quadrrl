# AIRC 2027 paper: how to reproduce

45 policies: the eight Table I conditions and the rescaled B2 flat arm, each with seeds 42, 0, 1, 2 and 3, trained for
1500 iterations and evaluated on the same 64 fixed episodes. `PROTOCOL.md` has the design and its dated amendment.
`run_manifest.json` lists every run.

Tested stack: Ubuntu 22.04, Isaac Sim 5.1.0, Isaac Lab 2.3.2, RSL-RL 3.0.1, PyTorch 2.7.0+cu128, RTX 5070 Laptop GPU
(8 GB). Analysis needs numpy, pandas, scipy and matplotlib.

## Check the results without training

The per-episode and per-seed data behind the paper are in `results/`.

```bash
python revision/airc2027/make_figures.py          # redraws the three figures from results/, no GPU
jupyter lab notebooks/airc_revision_analysis.ipynb  # recomputes the headline numbers from the raw episodes
```

| Paper | File in `results/` |
|---|---|
| Table I, training metrics | `grid_training_metrics.csv`, per seed in `grid_training_per_seed.csv` |
| Table II, errors in physical units | `grid_physical_metrics.csv`, per seed in `per_policy.csv` |
| Table III and Fig. 2, B2 torque rescaling | `b2_paired_summary.csv`, `b2_paired_seeds.csv` |
| Fig. 1 and Fig. 3 | `grid_training_per_seed.csv`, `grid_training_curves.csv` |
| Every evaluation episode | `per_episode.csv` |
| Agreement with the first (August 2026) campaign, seeds 42, 0, 1 | `replication_check.csv` |
| GPU-hours, run ledger with checkpoint SHA-256 | `gpu_hours.csv`, `run_ledger.csv` |

## Retrain and evaluate

**Use the pinned commit for training and evaluation.** Later commits clip observations at +/-100 and add NaN guards to
`train.py` and the height scan, so they are not the exact configuration used in the paper.

```bash
git worktree add ../quadrrl-airc e1918fc
export AIRC_REPO=$(realpath ../quadrrl-airc) AIRC_RUNS=<output dir> AIRC_PYTHON=<Isaac Lab python>
export PYTHONPATH=$AIRC_REPO/source/quadrrl
mkdir -p $AIRC_RUNS

$AIRC_PYTHON $AIRC_REPO/revision/airc2027/test_effort_scaled.py --headless   # reward checks
python3 $AIRC_REPO/revision/airc2027/run_campaign.py                         # train; rerun to resume
$AIRC_REPO/revision/airc2027/evaluate_all.sh                                 # evaluate finished runs

# from this checkout; overwrites results/
$AIRC_PYTHON revision/airc2027/analyze.py
$AIRC_PYTHON revision/airc2027/make_figures.py
```

- Progress is in `$AIRC_RUNS/ledger.jsonl`. `touch $AIRC_RUNS/PAUSE` holds before the next run. On a laptop, runs start
  only on mains power.
- `train.py` can exit 0 after an error, so a run counts only when `model_1499.pt` exists.
- On the machine above, retraining reproduced the August metrics to six decimals. Another GPU or driver may give
  slightly different values.
- Checkpoints and raw logs are not in the repository because of their size.
