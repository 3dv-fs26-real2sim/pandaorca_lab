"""Train the residual-PPO tracker on a single kinematic-replay demonstration.

The demo is a ``*_kinematic_replay.npz`` exported by ``dataset_replay``
(``scripts/export_kinematic_replay.py``). The default points at the egoverse
duck-pickup demo.

Usage::

    conda activate 3dv
    python scripts/train.py \\
        --kinematic_npz dataset_replay/data/egoverse/replay/20250804_104715_kinematic_replay.npz \\
        --num_envs 4096 --max_iterations 3000 --headless

To record short videos every ``--video_interval`` env-steps during training::

    python scripts/train.py --headless --enable_cameras \\
        --num_envs 64 --max_iterations 50 \\
        --video --video_length 100 --video_interval 300
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

from pandaorca_lab.replay_io import load_kinematic_replay


# Default demo (egoverse 50 Hz duck pickup, first 500 frames) — bundled in the
# package's data/. Originally exported from dataset_replay (see README →
# "Exporting a demo") and trimmed to 500 frames.
DEFAULT_NPZ = (
    "data/egoverse/"
    "20250804_104715_kinematic_replay_trim.npz"
)
# If left empty, the env's default duck USD is used.
DEFAULT_OBJECT_USD = ""


# ── CLI ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Pandaorca-Egoverse-H5Tracker-v0")
parser.add_argument("--kinematic_npz", default=DEFAULT_NPZ,
                    help="absolute path to a *_kinematic_replay.npz demo")
parser.add_argument("--object_usd", default=DEFAULT_OBJECT_USD,
                    help="override scene.object.spawn.usd_path")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_iterations", type=int, default=3000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--log_root", default="logs/pandaorca_egoverse_h5_tracker")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--video", action="store_true",
                    help="record short rollouts during training to <log_dir>/videos/")
parser.add_argument("--video_length", type=int, default=100,
                    help="length (in env-steps) of each recorded clip")
parser.add_argument("--video_interval", type=int, default=600,
                    help="trigger a recording every N env-steps")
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

# Peek demo length + fps before the long env build (numpy-only, no Isaac Sim).
npz_path = Path(args.kinematic_npz).resolve()
demo = load_kinematic_replay(npz_path)
T_full = demo.n_frames
fps = demo.fps or 50.0
s = max(0, args.start_frame)
e = T_full if args.end_frame < 0 else min(T_full, args.end_frame)
if e <= s:
    raise SystemExit(f"[train] empty window: start={args.start_frame}, end={args.end_frame}")
T_demo = e - s
print(f"[train] {npz_path.name}: {T_full} frames; using window [{s}, {e}) "
      f"= {T_demo} frames at {fps} Hz ({(T_demo - 1) / fps:.2f} s)")

# ── Boot Isaac Sim FIRST ─────────────────────────────────────────────────────
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# ── Everything below this line requires Isaac Sim booted ─────────────────────
import os
from datetime import datetime

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import pandaorca_lab.tasks.egoverse_h5_tracker  # noqa: F401 — gym.register


# Build env cfg from gym spec and patch per-demo fields.
env_cfg = gym.spec(args.task).kwargs["env_cfg_entry_point"]()
env_cfg.scene.num_envs = args.num_envs
env_cfg.kinematic_npz = str(npz_path)
env_cfg.h5_fps = fps
env_cfg.episode_length_s = (T_demo - 1) / fps + 0.5
env_cfg.seed = args.seed
env_cfg.start_frame = s
env_cfg.end_frame = e

# Control rate must equal the demo fps: actions.py advances the demo by exactly
# one frame per control step, so step_dt = decimation * sim.dt must be 1/fps.
# Derive decimation from sim.dt (instead of trusting the cfg default) so the
# policy is trained at the demo's native rate — and play.py, deriving the same
# value, rolls out at exactly that rate.
sim_hz = round(1.0 / env_cfg.sim.dt)
decimation = max(1, round(sim_hz / fps))
if abs(sim_hz / decimation - fps) > 1e-6:
    print(f"[train] WARN sim {sim_hz} Hz is not an integer multiple of demo "
          f"{fps} Hz; decimation={decimation} -> {sim_hz / decimation:.2f} Hz "
          f"control (playback rate will be approximate)")
env_cfg.decimation = decimation
env_cfg.sim.render_interval = decimation
print(f"[train] control {sim_hz / decimation:.1f} Hz "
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

# Logging.
log_root = os.path.abspath(args.log_root)
log_dir = os.path.join(log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
os.makedirs(log_dir, exist_ok=True)
print(f"[train] logging to {log_dir}")

# Agent cfg.
agent_cfg = gym.spec(args.task).kwargs["rsl_rl_cfg_entry_point"]()
agent_cfg.max_iterations = args.max_iterations
agent_cfg.seed = args.seed

# Build env + (optional) video wrapper + rsl_rl wrapper + train.
render_mode = "rgb_array" if args.video else None
env = gym.make(args.task, cfg=env_cfg, render_mode=render_mode)

if args.video:
    video_folder = os.path.join(log_dir, "videos", "train")
    os.makedirs(video_folder, exist_ok=True)
    video_kwargs = dict(
        video_folder=video_folder,
        step_trigger=lambda step, interval=args.video_interval: step % interval == 0,
        video_length=args.video_length,
        disable_logger=True,
        fps=int(round(fps)),  # real-time; don't fall back to gym's 30 fps default
    )
    print(f"[train] recording videos to {video_folder}")
    print(f"[train]   step_trigger=every {args.video_interval} steps, "
          f"video_length={args.video_length}")
    env = gym.wrappers.RecordVideo(env, **video_kwargs)

env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

runner = OnPolicyRunner(
    env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device
)
if args.resume:
    runner.load(os.path.join(log_root, "model_latest.pt"))

runner.learn(
    num_learning_iterations=agent_cfg.max_iterations,
    init_at_random_ep_len=False,
)
env.close()
simulation_app.close()
