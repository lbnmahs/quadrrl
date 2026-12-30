# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""B2 flat with the inherited torque penalty rescaled by Go2/B2 effort limits (one changed term)."""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

import quadrrl.tasks.manager_based.locomotion.legged.mdp as mdp
from quadrrl.robots.unitree import UNITREE_B2_CFG, UNITREE_GO2_CFG

from .flat_env_cfg import UnitreeB2FlatEnvCfg


def b2_effort_ratio() -> dict[str, float]:
    """L_Go2 / L_B2 per homologous joint group, read from the configured actuators."""
    go2_limit = UNITREE_GO2_CFG.actuators["legs"].effort_limit
    return {
        expr: go2_limit / actuator.effort_limit
        for actuator in UNITREE_B2_CFG.actuators.values()
        for expr in actuator.joint_names_expr
    }


@configclass
class UnitreeB2FlatEffortScaledEnvCfg(UnitreeB2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.dof_torques_l2 = RewTerm(
            func=mdp.joint_torques_l2_effort_scaled,
            weight=self.rewards.dof_torques_l2.weight,
            params={"effort_ratio": b2_effort_ratio()},
        )
