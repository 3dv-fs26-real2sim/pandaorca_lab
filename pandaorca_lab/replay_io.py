"""Read / write the NPZ demonstration contract shared with ``dataset_replay``.

Two file kinds, identical array layout, different provenance:

``<stem>_kinematic_replay.npz`` — the *input* demonstration, produced by
``dataset_replay/scripts/export_kinematic_replay.py`` (which owns all of the
calibration / quaternion / object-composition maths). The lab consumes it
verbatim; nothing from ``dataset_replay`` is imported at runtime.

``<stem>_dynamic_replay.npz`` — the *output* of a trained-policy rollout
(``scripts/play.py``), so a kinematic demo and its sim re-execution can be
compared frame-for-frame in the same arrays and frames.

Arrays (float32)::

    arm_ee_pose    (T, 7)   EE/wrist pose in robot-base (panda_link0) frame,
                            [x, y, z, qw, qx, qy, qz]; quaternion in URDF
                            panda_link8 convention.
    hand_joint_pos (T, 17)  absolute hand joint targets (meta.joint_names_hand).
    object_pose    (T, 7)   object pose in WORLD frame, [x,y,z, qw,qx,qy,qz].
                            Absent when the demo carries no tracked object.

``meta`` is a JSON string (see the README for the field list).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

SCHEMA_VERSION = "1.0"


@dataclass
class KinematicReplay:
    """In-memory view of a ``*_kinematic_replay.npz`` demonstration."""

    arm_ee_pose: np.ndarray              # (T, 7) base frame, wxyz (URDF link8)
    hand_joint_pos: np.ndarray           # (T, 17)
    object_pose: Optional[np.ndarray]    # (T, 7) world frame, wxyz; or None
    meta: dict

    @property
    def n_frames(self) -> int:
        return int(self.arm_ee_pose.shape[0])

    @property
    def fps(self) -> float:
        return float(self.meta.get("fps", 0.0))

    @property
    def has_object(self) -> bool:
        return self.object_pose is not None


def load_kinematic_replay(path: str | Path) -> KinematicReplay:
    """Load and validate a ``*_kinematic_replay.npz`` file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"kinematic replay npz not found: {path}")

    with np.load(path, allow_pickle=False) as d:
        files = set(d.files)
        for key in ("arm_ee_pose", "hand_joint_pos", "meta"):
            if key not in files:
                raise KeyError(
                    f"{path} missing required key {key!r}; found {sorted(files)}"
                )
        arm = np.asarray(d["arm_ee_pose"], dtype=np.float32)
        hand = np.asarray(d["hand_joint_pos"], dtype=np.float32)
        obj = (np.asarray(d["object_pose"], dtype=np.float32)
               if "object_pose" in files else None)
        meta = json.loads(str(d["meta"]))

    if arm.ndim != 2 or arm.shape[1] != 7:
        raise ValueError(f"arm_ee_pose must be (T, 7); got {arm.shape}")
    if hand.ndim != 2 or hand.shape[1] != 17:
        raise ValueError(f"hand_joint_pos must be (T, 17); got {hand.shape}")
    if arm.shape[0] != hand.shape[0]:
        raise ValueError(
            f"frame mismatch: arm {arm.shape[0]} vs hand {hand.shape[0]}"
        )
    if obj is not None:
        if obj.ndim != 2 or obj.shape[1] != 7:
            raise ValueError(f"object_pose must be (T, 7); got {obj.shape}")
        if obj.shape[0] != arm.shape[0]:
            raise ValueError(
                f"frame mismatch: arm {arm.shape[0]} vs object {obj.shape[0]}"
            )
    return KinematicReplay(arm, hand, obj, meta)


def write_dynamic_replay(
    path: str | Path,
    *,
    arm_ee_pose: np.ndarray,
    hand_joint_pos: np.ndarray,
    object_pose: Optional[np.ndarray],
    meta: dict,
) -> Path:
    """Write a rollout to ``<stem>_dynamic_replay.npz`` (same layout as input)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "arm_ee_pose": np.asarray(arm_ee_pose, dtype=np.float32),
        "hand_joint_pos": np.asarray(hand_joint_pos, dtype=np.float32),
        "meta": json.dumps(meta),
    }
    if object_pose is not None:
        arrays["object_pose"] = np.asarray(object_pose, dtype=np.float32)
    np.savez(path, **arrays)
    return path
