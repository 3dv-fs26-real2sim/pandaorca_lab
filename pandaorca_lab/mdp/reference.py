"""Reference buffer + reset event term for the residual tracker.

Loads the single demonstration this training run targets from a
``*_kinematic_replay.npz`` file (see :mod:`pandaorca_lab.replay_io` and the
README for the contract). All frame conventions are already baked in by
``dataset_replay``'s exporter, so this module does no quaternion / camera /
H5 maths — it just slices a frame window and stages the trajectories on GPU.

Frames (as documented in the npz ``meta``):

* ``arm_ee_pose``  — EE/wrist pose in robot-base (``panda_link0``) frame,
  ``[x, y, z, qw, qx, qy, qz]`` with the quaternion already in the URDF
  ``panda_link8`` convention the DiffIK action consumes.
* ``hand_joint_pos`` — absolute hand joint targets.
* ``object_pose`` — object pose in the world / env-local frame, wxyz.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from pandaorca_lab.replay_io import load_kinematic_replay


class ReferenceBuffer:
    """GPU-resident reference buffer for a single kinematic-replay demo.

    Attributes:
        T:      int, demo length in frames (after windowing).
        arm:    (T, 7) tensor, EE pose in robot-base frame, wxyz (URDF link8).
        hand:   (T, 17) tensor, absolute hand joint targets.
        obj_p:  (T, 3) tensor, object position in world / env-local frame.
        obj_q:  (T, 4) tensor, object orientation, wxyz.
        meta:   dict echoed from the npz (rig, fps, mount_xyz, ee_offset, ...).
    """

    def __init__(
        self,
        kinematic_npz: str | Path,
        device,
        *,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
    ):
        demo = load_kinematic_replay(kinematic_npz)
        if not demo.has_object:
            raise ValueError(
                f"{kinematic_npz} has no 'object_pose' — the residual tracker "
                f"needs an object trajectory. (maple demos without tracked "
                f"object data are not yet supported.)"
            )

        n_total = demo.n_frames
        s = max(0, int(start_frame))
        e = n_total if end_frame is None else min(n_total, int(end_frame))
        if e <= s:
            raise ValueError(
                f"Empty demo window: start_frame={start_frame}, "
                f"end_frame={end_frame} (demo length = {n_total})"
            )
        if s != 0 or e != n_total:
            print(f"[reference] using frame window [{s}, {e}) "
                  f"({e - s} of {n_total} frames)")

        arm = demo.arm_ee_pose[s:e]                 # (T, 7)
        hand = demo.hand_joint_pos[s:e]             # (T, 17)
        obj = demo.object_pose[s:e]                 # (T, 7)

        self.T = int(arm.shape[0])
        self.arm = torch.tensor(arm, dtype=torch.float32, device=device)
        self.hand = torch.tensor(hand, dtype=torch.float32, device=device)
        self.obj_p = torch.tensor(obj[:, :3], dtype=torch.float32, device=device)
        self.obj_q = torch.tensor(obj[:, 3:7], dtype=torch.float32, device=device)
        self.meta = demo.meta

        print(f"[reference] loaded {Path(kinematic_npz).name}: "
              f"rig={demo.meta.get('rig')} fps={demo.meta.get('fps')} "
              f"T={self.T}")

    def lookup(self, t_idx: torch.Tensor, field: str) -> torch.Tensor:
        t = t_idx.clamp(max=self.T - 1)
        return getattr(self, field)[t]

    def window(
        self, t_idx: torch.Tensor, field: str, horizon: int
    ) -> torch.Tensor:
        offsets = torch.arange(horizon, device=t_idx.device)
        t_grid = (t_idx.unsqueeze(-1) + offsets).clamp(max=self.T - 1)
        return getattr(self, field)[t_grid]


def reset_to_demo_t0(env, env_ids):
    """Reset the env to demo frame 0.

    First call: build the reference buffer, attach it to ``env._h5``, and
    initialise the per-env step counter.

    Every reset: snap each env's object root pose to its env-local frame-0
    pose plus that env's world origin.
    """
    if not hasattr(env, "_h5"):
        cfg = env.cfg
        end_frame = cfg.end_frame if cfg.end_frame >= 0 else None
        env._h5 = ReferenceBuffer(
            cfg.kinematic_npz,
            device=env.device,
            start_frame=cfg.start_frame,
            end_frame=end_frame,
        )
        env._step_in_demo = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )

    n = len(env_ids)
    env._step_in_demo[env_ids] = 0

    # obj_p / obj_q are in env-local world frame (relative to env_origin).
    # Add each env's world origin to land in absolute world space.
    obj = env.scene["object"]
    env_origins = env.scene.env_origins[env_ids]  # (n, 3)
    p0 = env._h5.obj_p[0].unsqueeze(0).expand(n, -1) + env_origins
    q0 = env._h5.obj_q[0].unsqueeze(0).expand(n, -1)
    pose7 = torch.cat([p0, q0], dim=-1)
    obj.write_root_pose_to_sim(pose7, env_ids=env_ids)
    obj.write_root_velocity_to_sim(
        torch.zeros((n, 6), device=env.device), env_ids=env_ids
    )
