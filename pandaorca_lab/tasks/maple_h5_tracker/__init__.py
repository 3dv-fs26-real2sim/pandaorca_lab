"""Gym registration for the maple task skeleton (scene + proprioception).

Object tracking is not yet wired — see ``maple_env_cfg.py`` for how to grow
this into a full tracker once maple object-trajectory data exists.
"""

import gymnasium as gym

from .maple_env_cfg import MapleEnvCfg
from .agents.rsl_rl_ppo_cfg import MaplePPORunnerCfg

gym.register(
    id="Pandaorca-Maple-H5Tracker-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": MapleEnvCfg,
        "rsl_rl_cfg_entry_point": MaplePPORunnerCfg,
    },
)
