"""Generate notebooks/airc_revision_analysis.ipynb. Execute it separately with nbconvert."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# AIRC 2027 revision analysis (E058)

45 policies (eight Table I conditions and the rescaled B2 flat arm, five seeds each), each evaluated on the same
64 fixed episodes.

Tables come from `revision/airc2027/analyze.py`. This notebook reads its outputs from
`revision/airc2027/results/`, recomputes the headline numbers from the raw episodes, and adds exploratory
breakdowns, which are labelled as such. Only the B2 training-curve plot needs the training logs; it is skipped
when they are absent. Do not re-execute `rsl_rl_performance.ipynb`: its saved outputs are the only remaining
per-seed record of the August runs.
""")
code("""
import io, json, os, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
from scipy import stats

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "scripts/analysis/rsl_rl_analysis_utils.py").exists())
AIRC_RUNS = Path(os.environ.get("AIRC_RUNS", ROOT.parent / "airc_runs"))
RES = ROOT / "revision/airc2027/results"
SEEDS = [42, 0, 1, 2, 3]
EXPORT = ROOT / "notebooks/exports/airc_revision"
EXPORT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import rsl_rl_analysis_utils as utils

ep = pd.read_csv(RES / "per_episode.csv")
pol = pd.read_csv(RES / "per_policy.csv")
sizes = ep.groupby(["condition", "train_seed"]).size()
assert len(sizes) == 45 and (sizes == 64).all()
print(len(sizes), "policies,", len(ep), "episodes")
""")
md("""
## 1. Replication check

Compares retrained seeds 42, 0 and 1 with the August value saved in `rsl_rl_performance.ipynb`.
""")
code("""
nb = json.loads((ROOT / "notebooks/rsl_rl_performance.ipynb").read_text())
aug = None
for c in nb["cells"]:
    for o in c.get("outputs", []):
        html = "".join(o.get("data", {}).get("text/html", []))
        if aug is None and "2026-08-11_15-13-18_seed0" in html:
            aug = pd.read_html(io.StringIO(html))[0]
cols = ["mean_reward", "track_lin_vel", "track_ang_vel", "episode_length", "steps_to_75pct"]
aug = aug[["experiment", "seed"] + cols]
new = pd.read_csv(RES / "replicate_training_per_seed.csv")
new["experiment"] = new.run_key.str.split("/").str[0]
assert new.timestamp.str.startswith("2026-12").all(), "replicates must be the December runs"
m = aug.merge(new, on=["experiment", "seed"], suffixes=("_aug", "_new"))
assert len(m) == 24
diff = pd.DataFrame({c: (m[c + "_aug"] - m[c + "_new"]).abs() for c in cols})
aug.to_csv(EXPORT / "table1_per_seed_august.csv", index=False)
print("Largest absolute per-seed difference over 24 runs (August values are stored to 6 decimals):")
display(diff.max().to_frame("max |Aug - Dec|"))
""")
md("## 2. Physical-unit metrics, eight conditions (mean ± sample SD, 5 seeds)")
code("""
grid = pd.read_csv(RES / "grid_physical_metrics.csv")
moving = ep[ep.category != "standing"]
trans = ep[ep.category.isin(["forward", "lateral", "combined"])]
chk = trans.groupby(["condition", "train_seed"]).planar_err.mean()
for _, r in grid.iterrows():  # independent recomputation from raw episodes
    assert np.isclose(chk[r.condition].loc[SEEDS].mean(), r.planar_err_mean, atol=1e-5)
fmt = lambda k, d: [f"{a:.{d}f} ± {b:.{d}f}" for a, b in zip(grid[k + "_mean"], grid[k + "_sd"])]
display(pd.DataFrame({"Robot": grid.robot, "Terrain": grid.terrain, "e_xy (m/s)": fmt("planar_err", 3),
    "e_psi (rad/s)": fmt("yaw_err", 3), "Survival (%)": fmt("moving_survival_pct", 1),
    "Standing drift (m/s)": fmt("standing_drift", 3), "Standing survival (%)": fmt("standing_survival_pct", 1)}))
cmd = np.hypot(trans.vx, trans.vy).groupby([trans.condition, trans.train_seed]).mean().iloc[0]
print(f"Error of a robot that never moves: {cmd:.3f} m/s")
""")
md("""
## 3. B2 torque rescaling, five matched seeds

Difference is rescaled minus original, with a 95% paired t interval (4 degrees of freedom).
""")
code("""
s = pd.read_csv(RES / "b2_paired_summary.csv").set_index("metric")
seeds = pd.read_csv(RES / "b2_paired_seeds.csv")
d = seeds[seeds.metric == "planar_err"].difference
half = stats.t.ppf(0.975, 4) * d.std(ddof=1) / 5**0.5
assert np.isclose(d.mean() - half, s.loc["planar_err", "ci95_low"])
display(s.loc[["planar_err", "yaw_err", "moving_survival_pct", "standing_drift", "standing_survival_pct", "torque_rms_nm"]].round(3))
for k in ["planar_err", "yaw_err", "moving_survival_pct"]:
    print(k); display(seeds[seeds.metric == k].set_index("seed")[["control", "rescaled", "difference"]].round(3))
display(Image(RES / "Fig_b2_paired.png", width=700))
""")
md("""
### Where the falls happen (exploratory, not in the frozen protocol)

Falls per 12 moving episodes in each category, or per 16 standing episodes.
""")
code("""
ep["fall"] = 1 - ep.survived
falls = ep[ep.condition.str.startswith(("b2_flat", "go2_flat"))].pivot_table(
    index=["condition", "train_seed"], columns="category", values="fall", aggfunc="sum").astype(int)
display(falls)
tot = ep[ep.condition.str.startswith("b2_flat")].groupby(["condition", "category"]).fall.agg(["sum", "count"])
tot["fall_pct"] = (100 * tot["sum"] / tot["count"]).round(1)
display(tot)
tot.to_csv(EXPORT / "b2_falls_by_category.csv")
""")
md("### B2 flat training curves (descriptive: the reward differs between arms)")
code("""
if (AIRC_RUNS / "logs/rsl_rl").exists():
    runs = {}
    for arm, exp in [("Original", "unitree_b2_flat"), ("Rescaled", "unitree_b2_flat_effort_scaled")]:
        for name, seed in utils.list_seed_runs(AIRC_RUNS / "logs/rsl_rl", exp, seeds=(42, 0, 1, 2, 3)):
            runs[arm, seed] = utils.load_tensorboard_metrics(AIRC_RUNS / "logs/rsl_rl" / exp / name)
    assert len(runs) == 10
    tags = [("Train/mean_episode_length", "Episode length (steps)"),
            ("Episode_Reward/track_lin_vel_xy_exp", "Linear tracking term (max 1.5)"),
            ("Episode_Reward/dof_torques_l2", "Torque penalty term")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
    for ax, (tag, label) in zip(axes, tags):
        for arm, col in [("Original", "C3"), ("Rescaled", "C0")]:
            dfs = [m[tag] for (a, _), m in runs.items() if a == arm]
            y = np.stack([f["value"].rolling(20, min_periods=1).mean().to_numpy() for f in dfs])
            x = np.arange(y.shape[1])
            ax.plot(x, y.T, color=col, lw=0.5, alpha=0.4)
            ax.plot(x, y.mean(0), color=col, lw=2, label=arm)
        ax.set(xlabel="Iteration", title=label)
    axes[0].legend()
    fig.savefig(EXPORT / "b2_training_curves.png", dpi=300)
    plt.show()
else:
    print("Training logs not found; set AIRC_RUNS to draw this plot.")
""")
md("## 4. Compute cost")
code("""
gpu = pd.read_csv(RES / "gpu_hours.csv")
led = pd.read_csv(RES / "run_ledger.csv")
bad = led[led.outcome == "failed"]
print(f"{(led.outcome == 'complete').sum()} completed runs; {len(bad)} failed attempts cost {bad.wall_h.sum() * 60:.1f} min in total (driver mismatch)")
display(gpu.round(2))
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = ROOT / "notebooks/airc_revision_analysis.ipynb"
nbf.write(nb, out)
print(out)
