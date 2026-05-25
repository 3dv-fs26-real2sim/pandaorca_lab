"""Residual action wrappers.

Two thin subclasses on top of Isaac Lab's built-in action terms:

* ``ResidualHandJointAction`` — joint-position control, composes
  ``Δhand`` with the demo hand command for the current frame.
* ``ResidualDiffIKAction`` — differential IK in absolute-pose mode,
  composes ``Δpos`` additively and ``Δrot`` multiplicatively
  (axis-angle 3-vector → quaternion → left-multiplied onto the reference
  wxyz quaternion).

Both wrappers read ``env._step_in_demo`` and ``env._h5`` (the reference
buffer set up by ``reference.reset_to_demo_t0``). The hand action is declared first in
``ActionsCfg`` so it owns the once-per-tick increment of
``env._step_in_demo``.
"""

from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.actions_cfg import (
    DifferentialInverseKinematicsActionCfg,
    JointPositionActionCfg,
)
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs.mdp.actions.task_space_actions import (
    DifferentialInverseKinematicsAction,
)
from isaaclab.utils import configclass


def _axis_angle_to_quat_wxyz(daxis: torch.Tensor) -> torch.Tensor:
    """Map an axis-angle 3-vector to a unit quaternion (wxyz).

    For a zero input, returns identity ``(1, 0, 0, 0)``.
    """
    ang = daxis.norm(dim=-1, keepdim=True)
    safe = ang.clamp(min=1e-8)
    axis = daxis / safe
    w = torch.cos(ang / 2)
    xyz = axis * torch.sin(ang / 2)
    return torch.cat([w, xyz], dim=-1)


def _quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Hand: residual on top of demo joint targets.
# ─────────────────────────────────────────────────────────────────────────────


class ResidualHandJointAction(JointPositionAction):
    """Joint position action with a per-step demo prior added in."""

    cfg: "ResidualHandJointActionCfg"

    def process_actions(self, actions: torch.Tensor) -> None:
        env = self._env
        # Advance the demo step counter exactly once per env step. The hand
        # action is registered first in ActionsCfg so this runs before the
        # arm action's process_actions on the same tick.
        env._step_in_demo = (env._step_in_demo + 1).clamp(max=env._h5.T - 1)

        bound = self.cfg.residual_bound
        delta = actions.clamp(-bound, bound)
        q_demo = env._h5.hand[env._step_in_demo]  # (E, 17)
        super().process_actions(q_demo + delta)


@configclass
class ResidualHandJointActionCfg(JointPositionActionCfg):
    class_type: type = ResidualHandJointAction
    residual_bound: float = 0.15


# ─────────────────────────────────────────────────────────────────────────────
# Arm: residual on top of demo EE-pose (absolute-pose DiffIK).
# ─────────────────────────────────────────────────────────────────────────────


class ResidualDiffIKAction(DifferentialInverseKinematicsAction):
    """DiffIK action that consumes a 6-D residual and applies it to the
    H5-recorded EE pose for the current step.

    Action dim is 6 (Δpos[3] + Δaxis-angle[3]) — distinct from the
    parent's 7-D absolute pose. We override ``action_dim`` and replace
    ``process_actions`` entirely to inject the absolute target into the
    underlying ``DifferentialIKController``.
    """

    cfg: "ResidualDiffIKActionCfg"

    @property
    def action_dim(self) -> int:
        return 6

    def process_actions(self, actions: torch.Tensor) -> None:
        env = self._env
        self._raw_actions[:] = actions

        bp = self.cfg.residual_pos_bound
        br = self.cfg.residual_rot_bound
        dpos = actions[:, :3].clamp(-bp, bp)
        daxis = actions[:, 3:6].clamp(-br, br)

        # NOTE: env._step_in_demo was already advanced by the hand action term.
        ref = env._h5.arm[env._step_in_demo]  # (E, 7) [x, y, z, qw, qx, qy, qz]
        p_ref = ref[:, :3]
        q_ref = ref[:, 3:7]  # wxyz, URDF panda_link8 frame

        q_delta = _axis_angle_to_quat_wxyz(daxis)
        q_total = _quat_mul_wxyz(q_delta, q_ref)

        target7 = torch.cat([p_ref + dpos, q_total], dim=-1)  # (E, 7) wxyz
        self._processed_actions[:6] = 0  # cosmetic; not used by parent

        ee_pos_curr, ee_quat_curr = self._compute_frame_pose()
        self._ik_controller.set_command(target7, ee_pos_curr, ee_quat_curr)


@configclass
class ResidualDiffIKActionCfg(DifferentialInverseKinematicsActionCfg):
    class_type: type = ResidualDiffIKAction
    residual_pos_bound: float = 0.03
    residual_rot_bound: float = 0.18
