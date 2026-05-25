"""Manager-based env config for the maple rig — SCENE + SKELETON only.

Maple rig (OakD capture):

- Walled scene: table + three collision walls (a U opening toward −X). No
  AprilTag (cosmetic on the real rig, omitted here).
- ``MAPLE_FPS = 10.0`` (OakD capture rate). ``decimation = 10`` over
  ``sim.dt = 1/100`` → 10 Hz control.
- Robot mount ``(-0.255, -0.350, 0.75)`` (maple overlay value).

Object tracking is **not yet wired**: no maple object-trajectory data exists
at the time of writing (``dataset_replay/data/maple`` ships only an H5 +
video, no pose ``.npz``). This file therefore provides a valid, registrable
proprioceptive env with plain joint-position control as a starting point.

To turn this into a full tracker once a maple ``*_kinematic_replay.npz`` is
available, mirror ``tasks/egoverse_h5_tracker/egoverse_env_cfg.py``: add the
duck/object RigidObjectCfg to the scene, swap the actions for the
``mdp.Residual*`` terms, add the reference-window observations + imitation
rewards, the ``mdp.reset_to_demo_t0`` event, and the ``mdp.demo_time_out`` /
``mdp.object_deviation_term`` terminations. The per-demo cfg hooks
(``kinematic_npz`` / ``start_frame`` / ``end_frame``) are already present.
"""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.envs import mdp
from isaaclab.managers import (
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import (
    RigidBodyMaterialCfg,
)
from isaaclab.utils import configclass

from pandaorca_lab import scene
from pandaorca_lab.robot import HAND_JOINT_NAMES

MAPLE_FPS = 10.0
_WALLS = scene.wall_cfgs()


# ── Scene ────────────────────────────────────────────────────────────────────
@configclass
class MapleSceneCfg(InteractiveSceneCfg):
    ground = scene.ground_cfg()
    dome_light = scene.dome_light_cfg()
    table = scene.table_cfg()
    # Three collision walls (U opening toward −X). No AprilTag.
    wall_back = _WALLS["wall_back"]
    wall_left = _WALLS["wall_left"]
    wall_right = _WALLS["wall_right"]
    robot = scene.robot_cfg(scene.MAPLE_MOUNT_XYZ)


# ── Actions (plain joint position; replace with mdp.Residual* for tracking) ──
@configclass
class ActionsCfg:
    arm = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        scale=1.0,
        use_default_offset=True,
    )
    hand = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=HAND_JOINT_NAMES,
        preserve_order=True,
        scale=1.0,
        use_default_offset=True,
    )


# ── Observations (proprioception only) ───────────────────────────────────────
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")}
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
            scale=0.2,
        )
        last_action = ObsTerm(func=mdp.last_action)
        enable_corruption = False
        concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


# ── Rewards (placeholder — no task objective until object data exists) ───────
@configclass
class RewardsCfg:
    alive = RewTerm(func=mdp.is_alive, weight=1.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-3)


# ── Terminations ─────────────────────────────────────────────────────────────
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


# ── Events ───────────────────────────────────────────────────────────────────
@configclass
class EventCfg:
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset")


# ── Env ──────────────────────────────────────────────────────────────────────
@configclass
class MapleEnvCfg(ManagerBasedRLEnvCfg):
    scene: MapleSceneCfg = MapleSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=False
    )
    # 10 Hz control: sim.dt = 1/100 s, decimation = 10 -> per-control = 1/10 s.
    decimation: int = 10
    is_finite_horizon: bool = True
    episode_length_s: float = 10.0

    # ── Per-demo hooks (unused until maple object data + tracking are wired) ──
    kinematic_npz: str = ""
    h5_fps: float = MAPLE_FPS
    start_frame: int = 0
    end_frame: int = -1

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=10,
        physics_material=RigidBodyMaterialCfg(
            static_friction=0.9, dynamic_friction=0.6
        ),
        physx=PhysxCfg(
            bounce_threshold_velocity=0.2,
            gpu_max_rigid_contact_count=2**20,
            gpu_max_rigid_patch_count=2**23,
        ),
    )
    viewer: ViewerCfg = ViewerCfg(
        eye=(0.6, 0.6, 1.6),
        lookat=(-0.25, -0.35, 0.85),
        resolution=(720, 720),
    )

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
