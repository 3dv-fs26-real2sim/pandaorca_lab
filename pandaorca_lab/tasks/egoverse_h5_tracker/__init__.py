"""Gym registration for the egoverse residual-PPO tracker task."""

import gymnasium as gym

from .egoverse_env_cfg import EgoverseEnvCfg
from .agents.rsl_rl_ppo_cfg import EgoversePPORunnerCfg

gym.register(
    id="Pandaorca-Egoverse-H5Tracker-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": EgoverseEnvCfg,
        "rsl_rl_cfg_entry_point": EgoversePPORunnerCfg,
    },
)
