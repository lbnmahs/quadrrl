"""Checks for the B2 effort-scaled torque penalty in the real environment. Run with --headless."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from types import SimpleNamespace

import gymnasium as gym
import torch

from isaaclab.envs.mdp import joint_torques_l2
from isaaclab_tasks.utils import load_cfg_from_registry

import quadrrl  # noqa: F401
from quadrrl.tasks.manager_based.locomotion.legged.mdp import joint_torques_l2_effort_scaled as Scaled

TASK = "Quadrrl-Velocity-Flat-Unitree-B2-EffortScaled-v0"


def fake_env(names, tau):
    asset = SimpleNamespace(joint_names=names, num_joints=len(names), data=SimpleNamespace(applied_torque=tau))
    return SimpleNamespace(scene={"robot": asset}, device=tau.device, num_envs=tau.shape[0])


def term(env, ratio):
    return Scaled(SimpleNamespace(params={"effort_ratio": ratio}), env)(env, ratio)


def main():
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    base = load_cfg_from_registry("Quadrrl-Velocity-Flat-Unitree-B2-v0", "env_cfg_entry_point")
    a, b = cfg.to_dict(), base.to_dict()
    ta, tb = a["rewards"].pop("dof_torques_l2"), b["rewards"].pop("dof_torques_l2")
    assert a == b, "something other than the torque term differs"
    assert ta["weight"] == tb["weight"] == -0.0002
    ratio = ta["params"]["effort_ratio"]

    cfg.scene.num_envs = 16
    env = gym.make(TASK, cfg=cfg).unwrapped
    env.reset()
    for _ in range(20):
        env.step(torch.randn(16, 12, device=env.device))
    robot = env.scene["robot"]
    names, tau = robot.joint_names, robot.data.applied_torque.clone()
    limit = torch.zeros(12, device=env.device)
    for act in robot.actuators.values():
        limit[act.joint_indices] = act.effort_limit[0]
    live = env.reward_manager.get_term_cfg("dof_torques_l2").func
    expected = (23.5 / limit) ** 2
    assert torch.allclose(live.coefficients, expected), "coefficients disagree with the live actuators"
    print("[TEST] joint, B2 limit, ratio, w*ratio^2")
    for n, l, c in zip(names, limit.tolist(), live.coefficients.tolist()):
        print(f"[TEST]   {n:16s} {l:6.1f} {c ** 0.5:.6f} {-0.0002 * c:.4e}")
    for leg in ("FL", "FR", "RL", "RR"):
        for part, lim in (("hip", 200.0), ("thigh", 200.0), ("calf", 320.0)):
            assert limit[names.index(f"{leg}_{part}_joint")] == lim

    ones = {k: 1.0 for k in ratio}
    e = fake_env(names, tau)
    assert torch.allclose(term(e, ones), joint_torques_l2(env)), "all-ones is not the original term"
    assert torch.allclose(term(e, ratio), live(env, ratio))
    # equal fractional effort costs the same as on Go2
    f = torch.rand(8, 12, device=env.device)
    assert torch.allclose(term(fake_env(names, f * limit), ratio), (f * 23.5).square().sum(1), rtol=1e-4)
    perm = torch.randperm(12).tolist()
    assert torch.allclose(term(fake_env([names[i] for i in perm], tau[:, perm]), ratio), term(e, ratio), rtol=1e-5)
    assert (term(fake_env(names, torch.zeros_like(tau)), ratio) == 0).all()
    # weight and dt are applied once by the reward manager
    r = env.reward_manager
    r.compute(dt=env.step_dt)
    i = r.active_terms.index("dof_torques_l2")
    assert torch.allclose(r._step_reward[:, i], -0.0002 * live(env, ratio), rtol=1e-5)
    print("[TEST] ALL PASS", flush=True)
    env.close()


main()
app.close()
