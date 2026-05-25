"""Termination terms."""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv


def demo_time_out(env: ManagerBasedRLEnv) -> torch.Tensor:
    """End of the loaded demo."""
    return env._step_in_demo >= env._h5.T - 1


#? What would be a good value for this? Should we even have this on? I think it makes sense to have if our 6D pose estimation is good enough. 
def object_deviation_term(
    env: ManagerBasedRLEnv, max_err: float = 0.10
) -> torch.Tensor:
    """Cancel the rollout when the object diverges too far from the reference.

    Doubles as the drop guard — a dropped object exceeds the threshold
    within a few sim steps.

    Compares in the env's *local* frame: the H5 ``obj_p`` is recorded in
    robot-root coordinates, while the sim's ``root_pos_w`` is world frame;
    they need ``env_origins`` removed to be comparable per-env.
    """
    p_sim_local = (
        env.scene["object"].data.root_pos_w - env.scene.env_origins
    )
    p_ref = env._h5.obj_p[env._step_in_demo]
    return (p_sim_local - p_ref).norm(dim=-1) > max_err
