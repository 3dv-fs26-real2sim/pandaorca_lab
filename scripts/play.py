"""Roll a trained checkpoint out on the demo and write a dynamic-replay NPZ.

The output mirrors the kinematic-replay contract (same arrays + frames) so a
demonstration and its sim re-execution diff cleanly. See
``pandaorca_lab.replay_io`` and the README.

Output ``<stem>_dynamic_replay.npz``::

    arm_ee_pose    (T-1, 7)   executed EE pose, robot-base frame, wxyz (URDF)
    hand_joint_pos (T-1, 17)  executed hand joint positions
    object_pose    (T-1, 7)   sim object pose, world frame, wxyz
    meta           JSON       rig, fps, mount_xyz, ee_offset, checkpoint,
                              source_kinematic_npz, n_frames, created_utc

Usage::

    conda activate 3dv
    python scripts/play.py \\
        --checkpoint logs/pandaorca_egoverse_h5_tracker/<run>/model_<N>.pt \\
        --video --enable_cameras
"""

from __future__ import annotations

import argparse
import datetime as _dt
from pathlib import Path

from isaaclab.app import AppLauncher

from pandaorca_lab.replay_io import load_kinematic_replay, write_dynamic_replay


DEFAULT_NPZ = (
    "data/egoverse/"
    "20250804_104715_kinematic_replay_trim.npz"
)
# Package root (pandaorca_lab/). Rollouts land under <root>/outputs/<rig>/,
# leaving data/ for the read-only input demos.
PACKAGE_ROOT = Path(__file__).resolve().parents[1]

# ── CLI ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Pandaorca-Egoverse-H5Tracker-v0")
parser.add_argument("--kinematic_npz", default=DEFAULT_NPZ,
                    help="the demo the checkpoint was trained on")
parser.add_argument("--object_usd", default="",
                    help="override scene.object.spawn.usd_path")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", default="",
                    help="output .npz (default: "
                         "outputs/<rig>/<stem>_dynamic_replay.npz)")
parser.add_argument("--video", action="store_true",
                    help="also record an MP4 to <dirname(out)>/videos/eval/")
parser.add_argument("--video_length", type=int, default=0,
                    help="frames to record (0 = full demo)")
parser.add_argument("--start_frame", type=int, default=0,
                    help="first demo frame to include (default 0)")
parser.add_argument("--end_frame", type=int, default=-1,
                    help="one past last demo frame to include "
                         "(default -1 = whole file; the bundled demo is "
                         "already trimmed to 500 frames)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if args.video:
    args.enable_cameras = True

# Peek demo (numpy-only) for length, fps, and provenance metadata.
npz_path = Path(args.kinematic_npz).resolve()
demo = load_kinematic_replay(npz_path)
T_full = demo.n_frames
fps = demo.fps or 50.0
s = max(0, args.start_frame)
e = T_full if args.end_frame < 0 else min(T_full, args.end_frame)
if e <= s:
    raise SystemExit(f"[play] empty window: start={args.start_frame}, end={args.end_frame}")
T_demo = e - s

if args.out:
    out_path = Path(args.out).resolve()
else:
    rig = demo.meta.get("rig") or "egoverse"
    stem = npz_path.stem.replace("_kinematic_replay", "")
    out_path = PACKAGE_ROOT / "outputs" / rig / f"{stem}_dynamic_replay.npz"
out_path.parent.mkdir(parents=True, exist_ok=True)

# ── Boot Isaac Sim ───────────────────────────────────────────────────────────
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# ── Imports requiring Isaac Sim ──────────────────────────────────────────────
import os
import gymnasium as gym
import numpy as np
import torch

# Workaround for CUSOLVER_STATUS_INTERNAL_ERROR on small-batch DiffIK
# matrix inverse with num_envs=1: prefer the magma backend over cuSOLVER.
if torch.cuda.is_available():
    try:
        torch.backends.cuda.preferred_linalg_library("magma")
    except Exception:
        pass
    _ = torch.inverse(torch.eye(6, device="cuda") + 1e-3 * torch.randn(6, 6, device="cuda"))
    torch.cuda.synchronize()
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import pandaorca_lab.tasks.egoverse_h5_tracker  # noqa: F401


env_cfg = gym.spec(args.task).kwargs["env_cfg_entry_point"]()
env_cfg.scene.num_envs = 1
env_cfg.kinematic_npz = str(npz_path)
env_cfg.h5_fps = fps
env_cfg.episode_length_s = (T_demo - 1) / fps + 0.5
env_cfg.start_frame = s
env_cfg.end_frame = e

# Control rate must equal the demo fps: actions.py advances the demo by exactly
# one frame per control step, so step_dt = decimation * sim.dt must be 1/fps for
# real-time playback. Derive decimation from sim.dt rather than trusting the
# cfg default, and match render_interval so one frame is rendered per step. This
# also makes the recorded video's render_fps (= 1/step_dt) exactly fps.
sim_hz = round(1.0 / env_cfg.sim.dt)
decimation = max(1, round(sim_hz / fps))
if abs(sim_hz / decimation - fps) > 1e-6:
    print(f"[play] WARN sim {sim_hz} Hz is not an integer multiple of demo "
          f"{fps} Hz; decimation={decimation} -> {sim_hz / decimation:.2f} Hz "
          f"control (playback rate will be approximate)")
env_cfg.decimation = decimation
env_cfg.sim.render_interval = decimation
print(f"[play] control {sim_hz / decimation:.1f} Hz "
      f"(sim {sim_hz} Hz / decimation {decimation}) = demo {fps} Hz")
if args.object_usd:
    import isaaclab.sim as sim_utils
    env_cfg.scene.object.spawn = sim_utils.UsdFileCfg(
        usd_path=args.object_usd,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=12,
            solver_velocity_iteration_count=4,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
    )

agent_cfg = gym.spec(args.task).kwargs["rsl_rl_cfg_entry_point"]()

# Build env. With --video, set render_mode="rgb_array" and wrap RecordVideo
# *before* RslRlVecEnvWrapper.
render_mode = "rgb_array" if args.video else None
env = gym.make(args.task, cfg=env_cfg, render_mode=render_mode)

video_length = args.video_length if args.video_length > 0 else (T_demo - 1)
if args.video:
    video_folder = str(out_path.parent / "videos" / "eval")
    os.makedirs(video_folder, exist_ok=True)
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=video_folder,
        step_trigger=lambda step: step == 0,
        video_length=video_length,
        disable_logger=True,
        name_prefix="rollout",
        fps=int(round(fps)),  # real-time; don't fall back to gym's 30 fps default
    )
    print(f"[play] recording video to {video_folder} at {int(round(fps))} fps")

env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(
    env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device
)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)

# EE wrist offset used for logging the arm pose (matches the env's body_offset
# and the kinematic-replay convention; echoed in the demo meta).
ee_offset = demo.meta.get("ee_offset", [0.13, 0.0, 0.07])

robot = env.unwrapped.scene["robot"]
hand_ids, _ = robot.find_joints(["right_.*"])

obs, _ = env.reset()
arm_log, hand_log, obj_p_log, obj_q_log = [], [], [], []

# Roll out exactly T_demo - 1 control steps.
for _ in range(T_demo - 1):
    with torch.inference_mode():
        actions = policy(obs)
    obs, _, _, _ = env.step(actions)

    base = env.unwrapped
    asset = base.scene["robot"]
    body_idx = asset.find_bodies("panda_link8")[0][0]
    from isaaclab.utils import math as math_utils

    body_pos_w = asset.data.body_pos_w[:, body_idx]
    body_quat_w = asset.data.body_quat_w[:, body_idx]
    root_pos_w = asset.data.root_pos_w
    root_quat_w = asset.data.root_quat_w
    body_pos_b, body_quat_b = math_utils.subtract_frame_transforms(
        root_pos_w, root_quat_w, body_pos_w, body_quat_w
    )
    offset = torch.tensor(
        ee_offset, device=body_pos_b.device, dtype=body_pos_b.dtype
    ).expand(body_pos_b.shape[0], -1)
    ident = torch.zeros_like(offset[:, :1].repeat(1, 4))
    ident[:, 0] = 1.0
    ee_pos_b, ee_quat_b = math_utils.combine_frame_transforms(
        body_pos_b, body_quat_b, offset, ident
    )

    arm_log.append(torch.cat([ee_pos_b, ee_quat_b], dim=-1)[0].cpu().numpy())
    hand_log.append(asset.data.joint_pos[0, hand_ids].cpu().numpy())
    obj_p_log.append(base.scene["object"].data.root_pos_w[0].cpu().numpy())
    obj_q_log.append(base.scene["object"].data.root_quat_w[0].cpu().numpy())

arm_ee_pose = np.stack(arm_log)
hand_joint_pos = np.stack(hand_log)
object_pose = np.concatenate([np.stack(obj_p_log), np.stack(obj_q_log)], axis=1)

meta = {
    "schema_version": "1.0",
    "kind": "dynamic_replay",
    "rig": demo.meta.get("rig"),
    "fps": fps,
    "n_frames": int(arm_ee_pose.shape[0]),
    "mount_xyz": demo.meta.get("mount_xyz"),
    "ee_offset": ee_offset,
    "quat_convention": "wxyz",
    "arm_frame": "panda_link0 (robot base); quaternion URDF panda_link8",
    "object_frame": "world",
    "joint_names_hand": demo.meta.get("joint_names_hand"),
    "checkpoint": str(Path(args.checkpoint).resolve()),
    "source_kinematic_npz": str(npz_path),
    "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
}

write_dynamic_replay(
    out_path,
    arm_ee_pose=arm_ee_pose,
    hand_joint_pos=hand_joint_pos,
    object_pose=object_pose,
    meta=meta,
)
print(f"[play] wrote {out_path}  ({arm_ee_pose.shape[0]} frames)")
env.close()
simulation_app.close()
