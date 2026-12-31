# Velocity benchmark

Train velocity-tracking policies with RSL-RL PPO and evaluate them on one fixed set of commands, with errors in m/s and
rad/s. Because the metrics do not depend on reward weights, they can be compared across robots.

Run everything from the repository root with the Isaac Lab Python, after the steps in the
[installation guide](../../docs/INSTALLATION.md). Analysis also needs pandas, scipy and matplotlib.

## Train and evaluate

```bash
# one policy
python benchmarks/velocity/run_benchmark.py all --conditions go2_flat --seeds 42

# everything: 9 conditions x 5 seeds, about 60 GPU-hours on an RTX 5070 Laptop GPU
python benchmarks/velocity/run_benchmark.py all
```

Use `train` or `evaluate` instead of `all` to run one stage, and `list` to see every run. Finished work is skipped, so
repeat the same command to resume. If you run out of GPU memory, lower `--num_envs`; results will then differ.

| Condition | Task |
|---|---|
| `anymal_c_flat_direct`, `anymal_c_rough_direct` | `Quadrrl-Velocity-{Flat,Rough}-Anymal-C-Direct-v0` |
| `anymal_d_flat`, `anymal_d_rough` | `Quadrrl-Velocity-{Flat,Rough}-Anymal-D-v0` |
| `go2_flat`, `go2_rough` | `Quadrrl-Velocity-{Flat,Rough}-Unitree-Go2-v0` |
| `b2_flat`, `b2_rough` | `Quadrrl-Velocity-{Flat,Rough}-Unitree-B2-v0` |
| `b2_flat_effort_scaled` | `Quadrrl-Velocity-Flat-Unitree-B2-EffortScaled-v0` |

Defaults are 4096 environments, 1500 iterations and seeds 42, 0, 1, 2 and 3. Output goes to `logs/velocity_benchmark/`:
checkpoints and TensorBoard logs in `logs/rsl_rl/`, evaluations in `eval/`, and run status in `ledger.jsonl`.

To evaluate a checkpoint trained elsewhere with this repository's RSL-RL script:

```bash
python benchmarks/velocity/evaluate.py --headless --task Quadrrl-Velocity-Flat-Unitree-Go2-v0 \
    --out my_eval --policy my_policy=/path/to/run/model_1499.pt
```

## Tables and figures

```bash
python benchmarks/velocity/analyze.py        # needs all runs; add --allow-partial for a subset
python benchmarks/velocity/make_figures.py   # needs only results/, no GPU
```

`analyze.py` overwrites `results/`, which holds reference results for all 45 runs:

| File | Content |
|---|---|
| `grid_training_metrics.csv`, `grid_training_per_seed.csv` | Final training metrics, summary and per seed |
| `grid_physical_metrics.csv`, `per_policy.csv` | Velocity errors and survival, summary and per seed |
| `b2_paired_summary.csv`, `b2_paired_seeds.csv` | B2 torque-penalty experiment |
| `grid_training_curves.csv` | Return per iteration |
| `per_episode.csv` | Every evaluation episode |
| `run_ledger.csv`, `gpu_hours.csv` | Run times and checkpoint SHA-256 |

[`notebooks/velocity_benchmark_analysis.ipynb`](../../notebooks/velocity_benchmark_analysis.ipynb) recomputes the headline
numbers from the raw episodes.

Reference stack: Isaac Sim 5.1.0, Isaac Lab 2.3.2, RSL-RL 3.0.1, PyTorch 2.7.0+cu128. Results can vary slightly with the
GPU, driver and library versions. The reference runs were trained before observation clipping at +/-100 and NaN guards
were added here. Over the first 30 iterations with seed 42, the current code gives identical rewards and losses in all
nine conditions; full runs have not been compared.

## Evaluation method

- **Commands:** 64 episodes per policy in `eval_bank.json`: 12 forward, 12 lateral, 12 yaw-only, 12 combined and 16
  standing. Each has a constant body-frame command, up to 1 m/s and 1 rad/s, for 20 s.
- **Conditions:** deterministic actions, no observation noise or pushes, nominal mass and fixed friction. Rough-terrain
  policies share one map.
- **Planar error:** `sqrt((vx - vx*)^2 + (vy - vy*)^2)` in m/s, over the 36 episodes with a translation command.
- **Yaw error:** `|wz - wz*|` in rad/s, over the 48 moving episodes.
- **Survival:** share of the 48 moving episodes without illegal base contact. Errors cover only the time survived, so
  read the two together. A robot that never moves scores about 0.73 m/s with full survival.
- **Uncertainty:** mean and sample SD across training seeds.

## B2 torque-penalty experiment

B2 inherits its torque penalty `w * sum(tau^2)` from the much smaller Go2. `b2_flat_effort_scaled` multiplies each
joint's torque by the ratio of Go2 to B2 effort limits (0.1175 for hip and thigh, 0.0734 for calf), so equal fractional
effort costs both robots the same. Nothing else changes. The two B2 flat conditions are compared seed by seed with a
95% paired t interval. To check the reward term in the simulator:

```bash
python benchmarks/velocity/test_effort_scaled.py --headless
```
