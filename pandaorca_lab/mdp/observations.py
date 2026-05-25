"""Observation terms specific to the H5 tracker env.

Generic terms (joint_pos, joint_vel, root_quat_w, last_action,
root_lin_vel_w, root_ang_vel_w) are re-exported as-is from
``isaaclab.envs.mdp`` in this package's ``mdp/__init__.py``. The
reference-window terms, the per-env normalised time, and a
local-frame object position term are defined here.
"""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg


def root_pos_local(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Root position in env-local frame (world − env_origin).

    The default ``isaaclab.envs.mdp.root_pos_w`` returns world-frame
    position. With multiple envs that means every env sees the object at
    its own world offset, while the H5 reference is recorded in
    robot-root coordinates — i.e. env-local. Use this term instead for
    the object so the policy's obj_pos input lines up frame-for-frame
    with the reference window.
    """
    asset = env.scene[asset_cfg.name]
    return asset.data.root_pos_w - env.scene.env_origins


def _h5_ready(env: ManagerBasedRLEnv) -> bool:
    """True once ``reset_to_demo_t0`` has attached the H5 buffer.

    ``ObservationManager._prepare_terms`` calls every obs term once at env
    construction time (to learn the tensor shape) — which is *before* the
    first reset, so ``env._h5`` may not exist yet. The probe only consults
    ``.shape`` of the returned tensor, so during that pre-reset window we
    return a correctly-shaped zero tensor.
    """
    return hasattr(env, "_h5") and hasattr(env, "_step_in_demo")


def ref_arm_window(env: ManagerBasedRLEnv, horizon: int = 4) -> torch.Tensor:
    """Next ``horizon`` H5 arm EE poses, flattened. Shape (E, horizon*7)."""
    if not _h5_ready(env):
        return torch.zeros((env.num_envs, horizon * 7), device=env.device)
    return env._h5.window(env._step_in_demo, "arm", horizon).flatten(1)


def ref_hand_window(env: ManagerBasedRLEnv, horizon: int = 4) -> torch.Tensor:
    """Next ``horizon`` H5 hand joint targets, flattened. Shape (E, horizon*17)."""
    if not _h5_ready(env):
        return torch.zeros((env.num_envs, horizon * 17), device=env.device)
    return env._h5.window(env._step_in_demo, "hand", horizon).flatten(1)


def ref_obj_window(env: ManagerBasedRLEnv, horizon: int = 4) -> torch.Tensor:
    """Next ``horizon`` reference object poses (pos + wxyz), flattened.

    Shape (E, horizon*7).
    """
    if not _h5_ready(env):
        return torch.zeros((env.num_envs, horizon * 7), device=env.device)
    p = env._h5.window(env._step_in_demo, "obj_p", horizon)
    q = env._h5.window(env._step_in_demo, "obj_q", horizon)
    return torch.cat([p, q], dim=-1).flatten(1)


def ref_obj_pose_now(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reference object pose at the current step, ``[x, y, z, qw, qx, qy, qz]``."""
    if not _h5_ready(env):
        return torch.zeros((env.num_envs, 7), device=env.device)
    p = env._h5.lookup(env._step_in_demo, "obj_p")
    q = env._h5.lookup(env._step_in_demo, "obj_q")
    return torch.cat([p, q], dim=-1)


def ref_normalised_time(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Episode progress in [0, 1], per env. Shape (E, 1)."""
    if not _h5_ready(env):
        return torch.zeros((env.num_envs, 1), device=env.device)
    return (env._step_in_demo.float() / max(env._h5.T - 1, 1)).unsqueeze(-1)


def ee_pose_b_wxyz(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    body_name: str = "panda_link8",
    body_offset_pos: tuple = (0.13, 0.0, 0.07),
) -> torch.Tensor:
    """Body pose in the asset's root frame at an optional local offset.

    Returns ``[x, y, z, qw, qx, qy, qz]`` per env. The offset is applied as
    a pure-translation in the body's local frame.
    """
    from isaaclab.utils import math as math_utils

    asset = env.scene[asset_cfg.name]
    body_idx = asset.find_bodies(body_name)[0][0]

    body_pos_w = asset.data.body_pos_w[:, body_idx]
    body_quat_w = asset.data.body_quat_w[:, body_idx]
    root_pos_w = asset.data.root_pos_w
    root_quat_w = asset.data.root_quat_w

    body_pos_b, body_quat_b = math_utils.subtract_frame_transforms(
        root_pos_w, root_quat_w, body_pos_w, body_quat_w
    )
    offset_pos = torch.tensor(
        body_offset_pos, dtype=body_pos_b.dtype, device=body_pos_b.device
    ).expand(body_pos_b.shape[0], -1)
    ident = torch.zeros_like(offset_pos[:, :1].repeat(1, 4))
    ident[:, 0] = 1.0
    ee_pos_b, ee_quat_b = math_utils.combine_frame_transforms(
        body_pos_b, body_quat_b, offset_pos, ident
    )
    return torch.cat([ee_pos_b, ee_quat_b], dim=-1)
