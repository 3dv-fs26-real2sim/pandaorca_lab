"""Reward terms for the H5 tracker env.

Centred on object tracking. Robot tracking is light — the residual policy
inherits the demo as a prior, so the arm/hand regs only stop the residual
from drifting. A terminal exponential bonus sharpens the goal pose match.
"""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg


# ---- helpers ----------------------------------------------------------------


def _quat_angle_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Angle between two wxyz unit quaternions, in radians. Shape (E,)."""
    dot = (a * b).sum(dim=-1).abs().clamp(max=1.0 - 1e-7)
    return 2.0 * torch.acos(dot)


def _ee_pos_in_root(
    env: ManagerBasedRLEnv,
    body_name: str,
    body_offset_pos: tuple,
) -> torch.Tensor:
    """EE position at offset, in robot root frame. Shape (E, 3)."""
    from isaaclab.utils import math as math_utils

    asset = env.scene["robot"]
    body_idx = asset.find_bodies(body_name)[0][0]
    body_pos_w = asset.data.body_pos_w[:, body_idx]
    body_quat_w = asset.data.body_quat_w[:, body_idx]
    root_pos_w = asset.data.root_pos_w
    root_quat_w = asset.data.root_quat_w
    body_pos_b, body_quat_b = math_utils.subtract_frame_transforms(
        root_pos_w, root_quat_w, body_pos_w, body_quat_w
    )
    offset = torch.tensor(
        body_offset_pos, dtype=body_pos_b.dtype, device=body_pos_b.device
    ).expand(body_pos_b.shape[0], -1)
    ident = torch.zeros_like(offset[:, :1].repeat(1, 4))
    ident[:, 0] = 1.0
    ee_pos_b, _ = math_utils.combine_frame_transforms(
        body_pos_b, body_quat_b, offset, ident
    )
    return ee_pos_b


# ---- object tracking --------------------------------------------------------


def _obj_pos_local(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Object position in the env's local frame (world − env_origin)."""
    return env.scene["object"].data.root_pos_w - env.scene.env_origins


def imitation_obj_pos_l1(env: ManagerBasedRLEnv) -> torch.Tensor:
    p_sim = _obj_pos_local(env)
    p_ref = env._h5.obj_p[env._step_in_demo]
    return -(p_sim - p_ref).norm(dim=-1)


def imitation_obj_rot(env: ManagerBasedRLEnv) -> torch.Tensor:
    q_sim = env.scene["object"].data.root_quat_w  # wxyz
    q_ref = env._h5.obj_q[env._step_in_demo]
    return -_quat_angle_wxyz(q_sim, q_ref)


def terminal_obj_pos(
    env: ManagerBasedRLEnv, sigma2_inv: float = 25.0
) -> torch.Tensor:
    is_final = (env._step_in_demo == env._h5.T - 1).float()
    p_sim = _obj_pos_local(env)
    p_T = env._h5.obj_p[-1].unsqueeze(0).expand_as(p_sim)
    err = (p_sim - p_T).pow(2).sum(-1)
    return is_final * torch.exp(-sigma2_inv * err)


def terminal_obj_rot(
    env: ManagerBasedRLEnv, sigma2_inv: float = 1.0
) -> torch.Tensor:
    is_final = (env._step_in_demo == env._h5.T - 1).float()
    q_sim = env.scene["object"].data.root_quat_w
    q_T = env._h5.obj_q[-1].unsqueeze(0).expand_as(q_sim)
    err = _quat_angle_wxyz(q_sim, q_T)
    return is_final * torch.exp(-sigma2_inv * err.pow(2))


# ---- arm / hand light regs --------------------------------------------------


def imitation_arm_pos_l1(
    env: ManagerBasedRLEnv,
    body_offset_pos: tuple = (0.13, 0.0, 0.07),
    body_name: str = "panda_link8",
) -> torch.Tensor:
    p_sim = _ee_pos_in_root(env, body_name, body_offset_pos)
    p_ref = env._h5.arm[env._step_in_demo, :3]
    return -(p_sim - p_ref).norm(dim=-1)


def imitation_hand_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot", joint_names=["right_.*"])
    asset = env.scene[asset_cfg.name]
    joint_ids, _ = asset.find_joints(asset_cfg.joint_names)
    q_sim = asset.data.joint_pos[:, joint_ids]
    q_ref = env._h5.hand[env._step_in_demo]
    return -(q_sim - q_ref).abs().mean(dim=-1)


# ---- residual regularisation -----------------------------------------------


def residual_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Squared L2 norm of the most recent residual action (raw, pre-clip)."""
    am = env.action_manager
    raws = []
    for term_name in am.active_terms:
        raws.append(am.get_term(term_name).raw_actions)
    a = torch.cat(raws, dim=-1)
    return a.pow(2).sum(dim=-1)


# ---- alive ------------------------------------------------------------------


def is_alive(env: ManagerBasedRLEnv) -> torch.Tensor:
    return torch.ones(env.num_envs, device=env.device)
