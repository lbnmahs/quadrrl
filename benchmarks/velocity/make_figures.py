#!/usr/bin/env python3
"""Draw the benchmark figures from the CSV files in results/. No training logs are needed.

    python make_figures.py [--out <dir>]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
N_SEEDS = 5
ROBOTS = [  # title, short label, flat and rough training experiment
    ("ANYmal-C Direct", "ANYmal C", "anymal_c_flat_direct", "anymal_c_rough_direct"),
    ("ANYmal-D Manager", "ANYmal D", "anymal_d_flat", "anymal_d_rough"),
    ("Unitree Go2", "Go2", "unitree_go2_flat", "unitree_go2_rough"),
    ("Unitree B2", "B2", "unitree_b2_flat", "unitree_b2_rough"),
]
FLAT, ROUGH = "#1f5a99", "#d9661f"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "axes.linewidth": 0.6,
})


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})  # reproducible file
    fig.savefig(out / f"{name}.png", dpi=300)


def return_length(out):
    with open(RESULTS / "grid_training_per_seed.csv") as handle:
        rows = list(csv.DictReader(handle))
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.0), layout="constrained")
    panels = [("mean_reward", "(a) Episode return"), ("episode_length", "(b) Episode length (steps)")]
    x = np.arange(len(ROBOTS))
    for ax, (key, title) in zip(axes, panels):
        for offset, column, colour, label in [(-0.2, 2, FLAT, "Flat"), (0.2, 3, ROUGH, "Rough")]:
            values = [[float(r[key]) for r in rows if r["experiment"] == robot[column]] for robot in ROBOTS]
            assert all(len(v) == N_SEEDS for v in values)
            ax.bar(x + offset, [np.mean(v) for v in values], 0.4, yerr=[np.std(v, ddof=1) for v in values],
                   color=colour, label=label, error_kw={"elinewidth": 0.8, "capsize": 1.5, "capthick": 0.8})
        ax.set_title(title)
        ax.set_xticks(x, [robot[1] for robot in ROBOTS], rotation=35, ha="right", rotation_mode="anchor")
        ax.tick_params(length=2)
        ax.grid(axis="y", linewidth=0.4, alpha=0.4)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0, 45)
    axes[0].legend(frameon=False, loc="upper left", ncols=2, borderaxespad=0.1, columnspacing=0.8, handlelength=1.2)
    axes[1].set_ylim(0, 1150)
    axes[1].axhline(1000, color="0.3", linestyle="--", linewidth=0.7)
    save(fig, out, "Fig_return_length")


def b2_paired(out):
    with open(RESULTS / "b2_paired_seeds.csv") as handle:
        rows = {(r["metric"], r["seed"]): (float(r["control"]), float(r["rescaled"])) for r in csv.DictReader(handle)}
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.95), layout="constrained")
    panels = [("planar_err", "Planar error (m/s)"), ("yaw_err", "Yaw error (rad/s)"),
              ("moving_survival_pct", "Survival (%)")]
    for ax, (metric, title) in zip(axes, panels):
        for seed, marker in zip(("42", "0", "1", "2", "3"), "osD^v"):
            ax.plot([0, 1], rows[metric, seed], marker=marker, markersize=3.5, linewidth=0.9, label=seed)
        ax.set_xticks([0, 1], ["Orig.", "Resc."])
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(*((0, 105) if metric == "moving_survival_pct" else (0, None)))
        ax.set_title(title)
        ax.tick_params(length=2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(0.728, color="0.4", linewidth=0.8, linestyle=":")  # a robot that never moves
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[:5], ["Seed " + labels[0], *labels[1:5]], ncols=5, loc="outside lower center",
               fontsize=7.5, handlelength=1.4, columnspacing=1.0, frameon=False)
    save(fig, out, "Fig_b2_paired")


def convergence(out):
    curves = defaultdict(list)
    with open(RESULTS / "grid_training_curves.csv") as handle:
        for r in csv.DictReader(handle):
            assert int(r["n_seeds"]) == N_SEEDS, r["condition"]
            curves[r["condition"]].append((float(r["mean_reward_mean"]), float(r["mean_reward_sd"])))
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.1), layout="constrained")
    steps = np.arange(1500)
    for ax, (title, _, flat, rough) in zip(axes, ROBOTS):
        for experiment, colour, style, label in [(flat, FLAT, "-", "Flat"), (rough, ROUGH, (0, (4, 1)), "Rough")]:
            mean, std = np.array(curves[experiment.replace("unitree_", "")]).T
            ax.plot(steps, mean, color=colour, linestyle=style, linewidth=1.0, label=label)
            ax.fill_between(steps, mean - std, mean + std, color=colour, alpha=0.2, linewidth=0)
        ax.set_title(title)
        ax.set_xticks([0, 500, 1000, 1500])
        ax.set_xlim(0, 1500)
        ax.set_xlabel("Training iteration")
        ax.tick_params(length=2)
        ax.grid(linewidth=0.4, alpha=0.4)
    axes[0].set_ylabel("Mean episode return")
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, out, "Fig_convergence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    target = parser.parse_args().out
    return_length(target)
    b2_paired(target)
    convergence(target)
