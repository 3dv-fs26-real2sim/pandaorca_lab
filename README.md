# pandaorca_lab

Isaac Lab residual-PPO tracker for the **ORCA-Franka pandaorca** robot
(7-DoF Franka Panda arm + 17-DoF right OrcaHand). A policy outputs a small
**residual** on top of a recorded teleoperation demonstration so the simulated
robot reproduces — and tightens — the demo's object trajectory.

The robot and the residual-PPO MDP are shared; two task modules differ only in
**scene** and **capture rate**:

| Task | Gym id | Scene | Rate | Status |
|---|---|---|---|---|
| `egoverse_h5_tracker` | `Pandaorca-Egoverse-H5Tracker-v0` | open desk (table only) | 50 Hz | full object tracker |
| `maple_h5_tracker` | `Pandaorca-Maple-H5Tracker-v0` | table + 3 collision walls (U opening toward −X, **no AprilTag**) | 10 Hz | **scene + skeleton** (object tracking not yet wired) |

Both rigs share the same table (1.0 × 1.4 m, top at z = 0.75 m) and robot;
egoverse mounts the base at `(-0.246, -0.350, 0.75)`, maple at
`(-0.255, -0.350, 0.75)`.

## Relationship to `dataset_replay` (no runtime dependency)

`pandaorca_lab` does **not** import `dataset_replay` at runtime. Instead the two
projects exchange self-describing NPZ files, so all of the calibration /
quaternion / camera maths stays in `dataset_replay` where it belongs:

```
                 export_kinematic_replay.py
  dataset_replay  ───────────────────────────►  <stem>_kinematic_replay.npz
  (H5 + calib +                                          │
   object pose)                                          ▼
                                              pandaorca_lab train.py / play.py
                                                          │
                            play.py rollout  ◄────────────┘
                                  └──────►  <stem>_dynamic_replay.npz
```

### Exporting a demo (run inside `dataset_replay`)

`dataset_replay/scripts/export_kinematic_replay.py` is **CPU-only** (it never
boots Isaac Sim) — it reuses the rig's existing calibration (Aria SAM-mask
refinement for egoverse, OakD AprilTag-PnP for maple, or the nominal pose),
converts the arm quaternion into the URDF frame, composes the object trajectory
into world frame, and writes the contract NPZ.

```bash
conda activate 3dv
cd dataset_replay
python scripts/export_kinematic_replay.py \
    --h5          data/egoverse/h5/20250804_104715.h5 \
    --object-traj data/egoverse/pose/20250804_104715_duck_vdahand.npz \
    --object-name duck
# -> dataset_replay/outputs/egoverse/replay/20250804_104715_kinematic_replay.npz

# then copy it into the lab's per-rig data dir to train on it:
cp outputs/egoverse/replay/20250804_104715_kinematic_replay.npz \
   ../pandaorca_lab/data/egoverse/
```

The result is written under `dataset_replay/outputs/<rig>/replay/`. Copy it into
`pandaorca_lab/data/<rig>/` yourself when you want to train on it. The rig
(`egoverse`/`maple`) is inferred from the path; the SAM desk mask is
auto-discovered at `data/egoverse/desk/<stem>_desk.npz`. Pass `--no-refine`
(egoverse) / `--no-calibrate` (maple) to fall back to the nominal camera pose.

## The NPZ contract

Both file kinds share the same array layout and frames.

`<stem>_kinematic_replay.npz` — the **input** demonstration:

| key | shape | frame / meaning |
|---|---|---|
| `arm_ee_pose` | (T, 7) float32 | EE/wrist pose in **robot-base (`panda_link0`) frame**, `[x,y,z, qw,qx,qy,qz]`; quaternion already in URDF `panda_link8` convention. Drop-in DiffIK target. |
| `hand_joint_pos` | (T, 17) float32 | absolute hand joint targets, ordered by `meta.joint_names_hand`. |
| `object_pose` | (T, 7) float32 | object pose in **world frame**, `[x,y,z, qw,qx,qy,qz]` (`T_world_cam @ T_cam_obj`). Absent if the demo has no tracked object. |
| `meta` | JSON string | see below |

`meta` fields: `schema_version, rig, fps, n_frames, mount_xyz[3], ee_offset[3],
T_world_cam[4][4], quat_convention="wxyz", arm_frame, object_frame,
joint_names_hand[17], object_name, arm_source ("actions"|"observations/qpos"),
source_h5, object_traj, calibration{method, …diagnostics}, created_utc`.

`<stem>_dynamic_replay.npz` — the **output** of a trained-policy rollout
(`play.py`): identical `arm_ee_pose` / `hand_joint_pos` / `object_pose` arrays
(T−1 frames, from sim), plus a `meta` blob with provenance (`rig, fps,
mount_xyz, ee_offset, checkpoint, source_kinematic_npz, created_utc`).

The two different frames (arm in base frame, object in world frame) are the
zero-conversion contract: `dataset_replay` produces both natively and the lab
consumes both natively. `meta.mount_xyz` relates the two frames.

Read/write helpers live in `pandaorca_lab/replay_io.py`
(`load_kinematic_replay`, `write_dynamic_replay`); they are pure-numpy and
importable without Isaac Sim.

## Install

### 1. Isaac Sim 5.1 + Isaac Lab v2.3.2

pandaorca_lab targets **official Isaac Lab v2.3.2** on **Isaac Sim 5.1** (pip
install).

```bash
# (a) create + activate the conda env (Isaac Lab's helper, or make your own)
./isaaclab.sh --conda 3dv          # or: conda create -n 3dv python=3.11
conda activate 3dv

# (b) Isaac Sim 5.1 via pip
pip install --upgrade pip
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

# (c) Isaac Lab extensions + rsl_rl (the RL framework train.py/play.py use)
./isaaclab.sh --install rsl_rl

# (d) verify
./isaaclab.sh -p -c "import isaaclab, isaaclab_rl; print(isaaclab.__version__)"
```

Follow the official Isaac Lab documentation for more information.

### 2. pandaorca_lab

```bash
conda activate 3dv
pip install -e .
```

All USDs ship inside the package, so no external asset path is needed: the
robot USD (`orcav1b_franka_vmnt_v10_flattened.usd`) sits at the top of
`pandaorca_lab/assets/` (referenced by `robot.ROBOT_USD_PATH`) and object USDs
live in `pandaorca_lab/assets/objects/` (referenced via `scene.DUCK_USD`).
Regenerate the duck — or convert any other mesh — with the offline converter
(writes into `pandaorca_lab/assets/objects/` by default):

```bash
python scripts/convert_object_to_usd.py \
    --obj <DUCK_OBJ_PATH> \
    --scale 0.001 --mass 0.05          # -> pandaorca_lab/assets/objects/duck.usd
```

## Bundled demo (egoverse only)

`pandaorca_lab/data/egoverse/20250804_104715_kinematic_replay_trim.npz` ships with
the package — the **first 500 frames** of the egoverse duck pickup (50 Hz;
trimmed from the full `20250804_104715_kinematic_replay.npz`, also bundled, which
is the complete 1199-frame export of
`dataset_replay/data/egoverse/h5/20250804_104715.h5`). The 500-frame trim is the
default `--kinematic_npz` for both scripts, so training and eval run on those
first 500 frames out of the box (no re-export from `dataset_replay`). Point
`--kinematic_npz` at the full file to use all 1199 frames.

The **maple** task ships **no demo and no default data**: `dataset_replay/data/maple`
has no object trajectory yet, so the maple env is a registrable scene + skeleton
only (see [Maple status](#maple-status)). Neither script defaults to a maple demo.

## Quickstart — example train + rollout, with video

### 1. Train, recording training-rollout clips

```bash
python scripts/train.py \
    --headless --enable_cameras \
    --num_envs 4096 --max_iterations 1500 \
    --video --video_length 200 --video_interval 300
```

- `--video` requires `--enable_cameras`; a clip of `--video_length` env-steps is
  recorded every `--video_interval` env-steps (from env 0, using the cfg viewer).
- Outputs: training clips at
  `logs/pandaorca_egoverse_h5_tracker/<timestamp>/videos/train/*.mp4`, with
  checkpoints `model_<N>.pt` in the same run directory.
- Quick smoke test instead: `--num_envs 64 --max_iterations 50`.

### 2. Roll out the trained policy, recording an eval video

```bash
RUN=$(ls -td logs/pandaorca_egoverse_h5_tracker/*/ | head -1)   # newest run
CKPT=$(ls -t "$RUN"model_*.pt | head -1)                         # newest checkpoint
python scripts/play.py --checkpoint "$CKPT" --video --enable_cameras
```

- Sim re-execution: `pandaorca_lab/outputs/egoverse/20250804_104715_trim_dynamic_replay.npz`
  — same arrays/frames as the input demo (500 frames), so you can diff them to score tracking.
- Eval video: `pandaorca_lab/outputs/egoverse/videos/eval/rollout-*.mp4` (next to
  the dynamic-replay npz), recorded at the demo's native fps (real-time).

Rollouts are written under `outputs/<rig>/` (the rig is read from the demo
`meta`), keeping `data/` for the read-only input demos.

### Useful flags (both scripts)

- `--kinematic_npz <path>` — train / eval on a different demo.
- `--start_frame / --end_frame` — window into the demo (`--end_frame -1` = full clip).
- `--object_usd <path>` — override the spawned object USD.
- `--out <path>` (play only) — where to write the `*_dynamic_replay.npz`
  (default `outputs/<rig>/<stem>_dynamic_replay.npz`; its eval video goes to
  `<out dir>/videos/eval/`).

## Frame & convention notes

- **World frame**: Z-up, 1 m units, origin at the combined table centre in XY,
  top at z = 0.75 m. +X points away from the operator/camera (the robot faces
  +X); −Y is the right table cell where the robot is mounted.
- **Arm**: EE/wrist pose is expressed in the **robot base** frame (what Isaac
  Lab's DiffIK and the Lula-recorded teleop both use); the quaternion is in the
  URDF `panda_link8` convention after the tool→URDF fix applied by the exporter.
- **EE offset** `(0.13, 0.0, 0.07)` (in `panda_link8` local frame) is the teleop
  wrist convention the demos were recorded against; it is the DiffIK body offset
  and is echoed in each NPZ's `meta.ee_offset`.
- **Object**: world frame, wxyz; the policy observes it in env-local frame
  (world − env_origin) so all parallel envs share one coordinate frame.

## Maple status

`dataset_replay/data/maple` currently ships only an H5 + videos — **no
object-trajectory `.npz`** — so the maple task is a registrable scene + skeleton
(table + walls + robot, plain joint-position control, proprioceptive obs, alive
reward). To grow it into a full tracker once a maple object trajectory exists,
export a maple `*_kinematic_replay.npz` and mirror
`tasks/egoverse_h5_tracker/egoverse_env_cfg.py` (add the object, the
`mdp.Residual*` actions, the reference-window observations + imitation rewards,
the `reset_to_demo_t0` event, and the demo/deviation terminations). The per-demo
cfg hooks (`kinematic_npz`, `start_frame`, `end_frame`) are already present in
`maple_env_cfg.py`.

## Layout

```
pandaorca_lab/
├── pyproject.toml
├── README.md
├── assets/                   # USDs shipped with the package (self-contained)
│   ├── orcav1b_franka_vmnt_v10_flattened.usd   # robot (scene-shared)
│   └── objects/                                # dynamic object USDs
│       └── duck.usd
├── data/                     # bundled input demos (egoverse only, read-only)
│   └── egoverse/
│       ├── 20250804_104715_kinematic_replay_trim.npz   # first 500 frames (default)
│       └── 20250804_104715_kinematic_replay.npz        # full 1199-frame export
├── outputs/                  # play.py rollouts (per rig): *_dynamic_replay.npz + eval videos
│   └── egoverse/
├── pandaorca_lab/
│   ├── robot.py              # shared PANDAORCA_CFG + HAND_JOINT_NAMES
│   ├── scene.py              # shared table / walls / robot-mount + asset paths
│   ├── replay_io.py          # NPZ contract load/write (pure numpy)
│   ├── mdp/                  # shared residual-PPO MDP terms
│   │   ├── actions.py        # ResidualDiffIKAction, ResidualHandJointAction
│   │   ├── reference.py      # ReferenceBuffer + reset_to_demo_t0 (npz-fed)
│   │   ├── observations.py   # reference windows, ee pose, local obj pos
│   │   ├── rewards.py        # object/arm/hand imitation + terminal bonuses
│   │   └── terminations.py   # demo time-out + object-deviation guard
│   └── tasks/
│       ├── egoverse_h5_tracker/   # Pandaorca-Egoverse-H5Tracker-v0
│       └── maple_h5_tracker/      # Pandaorca-Maple-H5Tracker-v0 (skeleton)
└── scripts/
    ├── train.py                  # consumes *_kinematic_replay.npz
    ├── play.py                   # writes *_dynamic_replay.npz
    └── convert_object_to_usd.py  # offline mesh → USD (asset prep)
```
