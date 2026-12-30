"""Write the frozen evaluation bank and run manifest. Deterministic: no random numbers."""
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
MAG = [0.25, 0.40, 0.55, 0.70, 0.85, 1.00]
LEVELS = [1, 3, 5, 7]  # start-tile rows (of 10) = difficulty strata
COLS = [0, 4, 8, 12, 16, 18, 2, 6, 10, 14, 17, 19, 1, 5, 9, 13]  # sub-terrain columns (of 20)


def bank():
    cmds = []
    signed = [s * m for m in MAG for s in (1, -1)]
    cmds += [("forward", (v, 0.0, 0.0)) for v in signed]
    cmds += [("lateral", (0.0, v, 0.0)) for v in signed]
    cmds += [("yaw", (0.0, 0.0, v)) for v in signed]
    for i in range(12):
        sx, sy, sw = (1 if i & 1 else -1), (1 if i & 2 else -1), (1 if (i // 4 + i) % 2 else -1)
        cmds.append(("combined", (sx * MAG[i % 6], sy * MAG[(i + 2) % 6], sw * MAG[(i + 4) % 6])))
    cmds += [("standing", (0.0, 0.0, 0.0))] * 16
    out, count = [], {}
    for i, (cat, c) in enumerate(cmds):
        k = count[cat] = count.get(cat, -1) + 1
        out.append(dict(trial_id=i, category=cat, vx=c[0], vy=c[1], wz=c[2],
                        yaw0=round(2 * math.pi * ((i * 5) % 16) / 16 - math.pi, 6),
                        level=LEVELS[(k + k // 4) % 4], col=COLS[(i * 3) % 16]))
    return dict(version=1, horizon_steps=1000, step_dt=0.02, terrain_seed=2027, episodes=out)


CONDITIONS = [  # condition, task, experiment
    ("b2_flat", "Quadrrl-Velocity-Flat-Unitree-B2-v0", "unitree_b2_flat"),
    ("b2_flat_effort_scaled", "Quadrrl-Velocity-Flat-Unitree-B2-EffortScaled-v0", "unitree_b2_flat_effort_scaled"),
    ("anymal_c_flat_direct", "Quadrrl-Velocity-Flat-Anymal-C-Direct-v0", "anymal_c_flat_direct"),
    ("anymal_d_flat", "Quadrrl-Velocity-Flat-Anymal-D-v0", "anymal_d_flat"),
    ("go2_flat", "Quadrrl-Velocity-Flat-Unitree-Go2-v0", "unitree_go2_flat"),
    ("anymal_c_rough_direct", "Quadrrl-Velocity-Rough-Anymal-C-Direct-v0", "anymal_c_rough_direct"),
    ("anymal_d_rough", "Quadrrl-Velocity-Rough-Anymal-D-v0", "anymal_d_rough"),
    ("go2_rough", "Quadrrl-Velocity-Rough-Unitree-Go2-v0", "unitree_go2_rough"),
    ("b2_rough", "Quadrrl-Velocity-Rough-Unitree-B2-v0", "unitree_b2_rough"),
]


def manifest():
    c = {x[0]: x for x in CONDITIONS}
    order = [(arm, s) for s in (42, 0, 1, 2, 3) for arm in ("b2_flat", "b2_flat_effort_scaled")]
    order += [(x[0], s) for x in CONDITIONS[2:] for s in (42, 0, 1)]
    # Amendment 1: seeds 2 and 3 for the grid conditions that lack them, short runs first
    order += [(x[0], s) for x in CONDITIONS[2:] for s in (2, 3)]
    return dict(version=2, num_envs=4096, max_iterations=1500, final_iteration=1499,
                runs=[dict(run_id=f"{k}_seed{s}", condition=k, task=c[k][1], experiment=c[k][2], seed=s)
                      for k, s in order])


if __name__ == "__main__":
    (HERE / "eval_bank.json").write_text(json.dumps(bank(), indent=1) + "\n")
    (HERE / "run_manifest.json").write_text(json.dumps(manifest(), indent=1) + "\n")
    print(len(bank()["episodes"]), len(manifest()["runs"]))
