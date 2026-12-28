"""Fixed-bank evaluation in physical units for Direct and Manager QUADRRL policies.

One process evaluates one task with any number of checkpoints:
    python evaluate.py --task <id> --out <dir> --policy <policy_id>=<checkpoint> [--policy ...] --headless
"""

import argparse
import csv
import json
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--policy", action="append", required=True, help="policy_id=checkpoint path")
parser.add_argument("--bank", default=str(Path(__file__).parent / "eval_bank.json"))
parser.add_argument("--selftest", action="store_true", help="Run kinematic, termination and replay checks.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils.io import load_yaml
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry

import quadrrl  # noqa: F401

BANK = json.loads(Path(args.bank).read_text())
EPS = BANK["episodes"]
N, H = len(EPS), BANK["horizon_steps"]
GROUPS = {"hip": ("HAA", "hip"), "thigh": ("HFE", "thigh"), "calf": ("KFE", "calf")}


def velocity_errors(v_b, w_b, cmd):
    """Planar (m/s) and yaw-rate (rad/s) error in the base frame."""
    planar = torch.linalg.vector_norm(v_b[:, :2] - cmd[:, :2], dim=1)
    return planar, torch.abs(w_b[:, 2] - cmd[:, 2])


def make_cfg():
    cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    direct = not hasattr(cfg, "commands")
    cfg.seed = BANK["terrain_seed"]
    cfg.scene.num_envs = N
    cfg.sim.device = args.device
    cfg.episode_length_s = 2 * H * BANK["step_dt"]  # the evaluator, not the env, ends episodes at H
    # nominal dynamics, identical for every robot
    cfg.events.physics_material.params["static_friction_range"] = (0.8, 0.8)
    cfg.events.physics_material.params["dynamic_friction_range"] = (0.6, 0.6)
    cfg.events.add_base_mass = None
    terrain = cfg.terrain if direct else cfg.scene.terrain
    if terrain.terrain_type == "generator":
        gen = ROUGH_TERRAINS_CFG.copy()
        gen.seed, gen.curriculum = BANK["terrain_seed"], True
        # intersection of the ANYmal and Unitree training ranges; stairs and slopes are already common
        gen.sub_terrains["boxes"].grid_height_range = (0.05, 0.1)
        gen.sub_terrains["random_rough"].noise_range = (0.02, 0.06)
        gen.sub_terrains["random_rough"].noise_step = 0.02
        terrain.terrain_generator = gen
    if not direct:
        c = cfg.commands.base_velocity
        c.heading_command, c.ranges.heading, c.rel_standing_envs = False, None, 0.0
        c.resampling_time_range, c.debug_vis = (1.0e9, 1.0e9), False
        cfg.observations.policy.enable_corruption = False
        cfg.events.base_com = cfg.events.push_robot = cfg.events.base_external_force_torque = None
        cfg.events.reset_base.params = {"pose_range": {}, "velocity_range": {}}
        cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        cfg.curriculum.terrain_levels = None
    return cfg, direct


class Adapter:
    def __init__(self, env, direct):
        self.env, self.direct = env, direct
        self.robot = env.scene["robot"]
        self.dev = env.device
        self.cmd = torch.tensor([[e["vx"], e["vy"], e["wz"]] for e in EPS], device=self.dev)
        self.yaw = torch.tensor([e["yaw0"] for e in EPS], device=self.dev)
        self.snap = None
        # Both workflows compute rewards after physics and before auto-reset, so state read there is
        # the true post-step state, including the terminal step.
        if direct:
            inner = env._get_rewards
            env._get_rewards = lambda: (self._snapshot(), inner())[1]
        else:
            inner_c = env.reward_manager.compute
            env.reward_manager.compute = lambda dt: (self._snapshot(), inner_c(dt))[1]
        terrain = env._terrain if direct else env.scene.terrain
        if terrain.terrain_origins is not None:
            lv = torch.tensor([e["level"] for e in EPS], device=self.dev)
            col = torch.tensor([e["col"] for e in EPS], device=self.dev)
            terrain.env_origins[:] = terrain.terrain_origins[lv, col]
        self.origins = terrain.env_origins
        self.limit = torch.zeros(self.robot.num_joints, device=self.dev)
        for a in self.robot.actuators.values():
            self.limit[a.joint_indices] = a.effort_limit[0]
        self.groups = {
            g: [i for i, n in enumerate(self.robot.joint_names) if any(k in n for k in keys)]
            for g, keys in GROUPS.items()
        }
        assert sorted(sum(self.groups.values(), [])) == list(range(self.robot.num_joints))

    def _commands(self):
        return self.env._commands if self.direct else self.env.command_manager.get_term("base_velocity").vel_command_b

    def _snapshot(self):
        d = self.robot.data
        self.snap = (d.root_lin_vel_b.clone(), d.root_ang_vel_b.clone(), self._commands().clone(),
                     d.applied_torque.clone())

    def set_commands(self):
        self._commands()[:] = self.cmd

    def start(self, roll=None, vel_b=None):
        self.env.reset()
        self.env.episode_length_buf[:] = 0
        state = self.robot.data.default_root_state.clone()
        state[:, :3] += self.origins
        zero = torch.zeros_like(self.yaw)
        state[:, 3:7] = quat_from_euler_xyz(zero if roll is None else roll, zero, self.yaw)
        state[:, 7:] = 0.0
        if vel_b is not None:
            state[:, 7:10] = quat_apply(state[:, 3:7], vel_b)
        self.robot.write_root_pose_to_sim(state[:, :7])
        self.robot.write_root_velocity_to_sim(state[:, 7:])
        self.robot.write_joint_state_to_sim(self.robot.data.default_joint_pos, self.robot.data.default_joint_vel)
        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        for s in self.env.scene.sensors.values():
            s.update(0.0, force_recompute=True)
        self.set_commands()


def rollout(ad, wrapped, policy, roll=None, steps=H):
    ad.start(roll)
    obs = wrapped.get_observations()
    alive = torch.ones(N, dtype=torch.bool, device=ad.dev)
    z = lambda *s: torch.zeros(N, *s, device=ad.dev, dtype=torch.float64)  # noqa: E731
    acc = dict(n=z(), planar=z(), yaw=z(), v=z(3), tau2=z(ad.robot.num_joints))
    for _ in range(steps):
        assert torch.allclose(obs["policy"][alive][:, 9:12], ad.cmd[alive]), "policy saw a different command"
        obs, _, _, _ = wrapped.step(policy(obs))
        v, w, cmd, tau = ad.snap
        assert torch.allclose(cmd[alive], ad.cmd[alive]), "command changed during the step"
        planar, yaw = velocity_errors(v, w, ad.cmd)
        ok = alive & torch.isfinite(planar) & torch.isfinite(yaw)
        acc["n"] += ok
        acc["planar"] += torch.where(ok, planar, 0.0)
        acc["yaw"] += torch.where(ok, yaw, 0.0)
        vel = torch.stack([v[:, 0], v[:, 1], w[:, 2]], 1)
        acc["v"] += torch.where(ok[:, None], vel, 0.0)
        acc["tau2"] += torch.where(ok[:, None], tau.square(), 0.0)
        alive &= ~ad.env.reset_terminated
        assert not ad.env.reset_time_outs.any()
        ad.set_commands()  # auto-reset envs resample; keep the numeric command fixed for everyone
        obs = wrapped.get_observations() if not alive.all() else obs
    return acc, alive


def rows(policy_id, ad, acc, alive):
    n = acc["n"].clamp(min=1)
    tau2 = acc["tau2"] / n[:, None]
    frac2 = tau2 / ad.limit.double() ** 2
    out = []
    for i, e in enumerate(EPS):
        valid = int(acc["n"][i])
        r = dict(policy_id=policy_id, **e, survived=int(alive[i]),
                 termination="none" if alive[i] else "illegal_contact", valid_steps=valid,
                 duration_s=round(valid * BANK["step_dt"], 3))
        nan = float("nan")
        r["planar_err"] = float(acc["planar"][i] / n[i]) if valid else nan
        r["yaw_err"] = float(acc["yaw"][i] / n[i]) if valid else nan
        for k, name in enumerate(("mean_vx", "mean_vy", "mean_wz")):
            r[name] = float(acc["v"][i, k] / n[i]) if valid else nan
        r["torque_rms_nm"] = float(tau2[i].mean().sqrt())
        r["sum_tau2"] = float(tau2[i].sum())
        for g, ids in ad.groups.items():
            r[f"effort_frac_rms_{g}"] = float(frac2[i, ids].mean().sqrt())
        r["sum_frac2"] = float(frac2[i].sum())
        out.append(r)
    return out


def selftest(ad, wrapped, policy):
    vel = torch.tensor([[0.5, 0.0, 0.0]], device=ad.dev).repeat(N, 1)
    ad.start(vel_b=vel)
    v, w = ad.robot.data.root_lin_vel_b, ad.robot.data.root_ang_vel_b
    p, y = velocity_errors(v, w, vel)
    assert p.max() < 1e-3 and y.max() < 1e-3, f"rotated-frame check failed {p.max()} {y.max()}"
    p, _ = velocity_errors(v, w, vel + torch.tensor([[0.3, 0.4, 0.0]], device=ad.dev))
    assert torch.allclose(p, torch.full_like(p, 0.5), atol=1e-3), "known 0.5 m/s error check failed"
    roll = torch.zeros(N, device=ad.dev)
    roll[0] = torch.pi  # upside down: must terminate on base contact
    acc, alive = rollout(ad, wrapped, policy, roll)
    assert not alive[0] and 0 < acc["n"][0] < H, "forced termination not detected"
    assert (acc["n"][alive] == H).all(), "a surviving episode is not full length"
    a1, s1 = rollout(ad, wrapped, policy)
    a2, s2 = rollout(ad, wrapped, policy)
    d = (a1["planar"] / a1["n"] - a2["planar"] / a2["n"]).abs()
    print(f"[SELFTEST] PASS forced_term_steps={int(acc['n'][0])} replay_max_diff={d.max():.2e} "
          f"replay_mean_diff={d.mean():.2e} survival {int(s1.sum())}/{int(s2.sum())} of {N}", flush=True)
    print(f"[SELFTEST] joints={ad.robot.joint_names} limits={ad.limit.tolist()}", flush=True)


def main():
    t0 = time.time()
    cfg, direct = make_cfg()
    env = gym.make(args.task, cfg=cfg)
    # network and normalisation come from the run's own archived agent config
    agents = [load_yaml(str(Path(s.split("=", 1)[1]).parent / "params/agent.yaml")) for s in args.policy]
    assert all(a["policy"] == agents[0]["policy"] for a in agents), "checkpoints use different networks"
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agents[0]["clip_actions"])
    runner = OnPolicyRunner(wrapped, agents[0], log_dir=None, device=args.device)
    ad = Adapter(env.unwrapped, direct)
    assert abs(env.unwrapped.step_dt - BANK["step_dt"]) < 1e-9
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[EVAL] setup_s={time.time() - t0:.1f}", flush=True)
    with torch.inference_mode():
        for spec in args.policy:
            pid, ckpt = spec.split("=", 1)
            t = time.time()
            runner.load(ckpt, load_optimizer=False, map_location=args.device)
            assert runner.current_learning_iteration == 1499 or args.selftest, runner.current_learning_iteration
            policy = runner.get_inference_policy(args.device)
            if args.selftest:
                selftest(ad, wrapped, policy)
            res = rows(pid, ad, *rollout(ad, wrapped, policy))
            with open(out / f"{pid}.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(res[0]))
                wr.writeheader()
                wr.writerows(res)
            mv = [r for r in res if r["category"] in ("forward", "lateral", "combined")]
            print(f"[EVAL] {pid} iter={runner.current_learning_iteration} wall_s={time.time() - t:.1f} "
                  f"planar={sum(r['planar_err'] for r in mv) / len(mv):.4f} "
                  f"survived={sum(r['survived'] for r in res)}/{N}", flush=True)
    print("[EVAL] DONE", flush=True)
    env.close()


main()
app.close()
