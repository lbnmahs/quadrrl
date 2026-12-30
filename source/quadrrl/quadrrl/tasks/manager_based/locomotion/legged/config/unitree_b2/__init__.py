# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

_FAIR_AGENT = "quadrrl.tasks.manager_based.locomotion.agents.fair_rsl_rl_ppo_cfg"

gym.register(
    id="Quadrrl-Velocity-Flat-Unitree-B2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:UnitreeB2FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeB2FlatPPORunnerCfg",
    },
)

gym.register(
    id="Quadrrl-Velocity-Rough-Unitree-B2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:UnitreeB2RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeB2RoughPPORunnerCfg",
    },
)

gym.register(
    id="Quadrrl-Velocity-Flat-Unitree-B2-Fair-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.fair_env_cfg:UnitreeB2FlatFairEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_FAIR_AGENT}:UnitreeB2FlatFairPPORunnerCfg",
    },
)

gym.register(
    id="Quadrrl-Velocity-Rough-Unitree-B2-Fair-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.fair_env_cfg:UnitreeB2RoughFairEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_FAIR_AGENT}:UnitreeB2RoughFairPPORunnerCfg",
    },
)

# AIRC 2027 revision: only the torque penalty differs from Quadrrl-Velocity-Flat-Unitree-B2-v0.
gym.register(
    id="Quadrrl-Velocity-Flat-Unitree-B2-EffortScaled-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.effort_scaled_env_cfg:UnitreeB2FlatEffortScaledEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeB2FlatPPORunnerCfg",
    },
)
