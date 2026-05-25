"""Manager-based env config for the egoverse residual-PPO tracker.

Egoverse rig (Aria capture):

- Open-desk scene: table + duck object + robot (no walls, no AprilTag).
- ``H5_FPS = 50.0`` (Aria capture rate). ``decimation = 2`` over
  ``sim.dt = 1/100`` → per-control step = 0.02 s = 1/H5_FPS, so the demo's
  ``T-1`` control steps cover the full clip.
- Demonstration is read from a ``*_kinematic_replay.npz`` (exported by
  ``dataset_replay``); the EE pose / hand / object trajectories arrive in
  the lab's frames already, so this env imports nothing from dataset_replay.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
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

from pandaorca_lab import mdp, scene
from pandaorca_lab.robot import HAND_JOINT_NAMES


# EE-wrist offset (in panda_link8 local frame) — the convention the teleop
# demonstration was recorded against (dataset_replay EE_WRIST_OFFSET_IN_LINK8;
# also echoed in each kinematic_replay.npz ``meta.ee_offset``).
EE_OFFSET = (0.13, 0.0, 0.07)
REF_HORIZON_K = 4
H5_FPS = 50.0  # egoverse Aria capture rate


# ── Scene ────────────────────────────────────────────────────────────────────
@configclass
class EgoverseSceneCfg(InteractiveSceneCfg):
    ground = scene.ground_cfg()
    dome_light = scene.dome_light_cfg()
    table = scene.table_cfg()
    # Single dynamic object — the duck mesh. Converted offline from the
    # source OBJ via ``scripts/convert_object_to_usd.py`` and shipped in the
    # package at ``pandaorca_lab/assets/objects/duck.usd`` (see ``scene.DUCK_USD``).
    # The bound visual_material overrides the imported textures with flat yellow.
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=scene.DUCK_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=12,
                solver_velocity_iteration_count=4,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.85, 0.1), metallic=0.0, roughness=0.6
            ),
        ),
        # Placeholder pose; reset_to_demo_t0 overwrites with the frame-0 pose.
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.2, -0.3, 0.78)),
    )
    robot = scene.robot_cfg(scene.EGOVERSE_MOUNT_XYZ)


# ── Actions ──────────────────────────────────────────────────────────────────
@configclass
class ActionsCfg:
    # Hand action MUST be declared first — its process_actions advances
    # env._step_in_demo, which the arm action then reads.
    actions_hand = mdp.ResidualHandJointActionCfg(
        asset_name="robot",
        joint_names=HAND_JOINT_NAMES,
        preserve_order=True,
        residual_bound=0.15,
    )
    actions_arm = mdp.ResidualDiffIKActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="panda_link8",
        body_offset=mdp.ResidualDiffIKActionCfg.OffsetCfg(
            pos=EE_OFFSET,
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        residual_pos_bound=0.03,
        residual_rot_bound=0.18,
        scale=1.0,
        controller=DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method="dls",
        ),
    )


# ── Observations ─────────────────────────────────────────────────────────────
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")}
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": SceneEntityCfg("robot")},
            scale=0.2,
        )
        ee_pose = ObsTerm(
            func=mdp.ee_pose_b_wxyz,
            params={
                "body_name": "panda_link8",
                "body_offset_pos": EE_OFFSET,
            },
        )
        # Env-local position (world − env_origin) so the policy sees the
        # same coordinate frame as the reference window.
        obj_pos = ObsTerm(
            func=mdp.root_pos_local,
            params={"asset_cfg": SceneEntityCfg("object")},
        )
        obj_quat = ObsTerm(
            func=mdp.root_quat_w,
            params={"asset_cfg": SceneEntityCfg("object")},
        )
        obj_lin_v = ObsTerm(
            func=mdp.root_lin_vel_w,
            params={"asset_cfg": SceneEntityCfg("object")},
        )
        obj_ang_v = ObsTerm(
            func=mdp.root_ang_vel_w,
            params={"asset_cfg": SceneEntityCfg("object")},
            scale=0.2,
        )
        ref_arm_window = ObsTerm(
            func=mdp.ref_arm_window, params={"horizon": REF_HORIZON_K}
        )
        ref_hand_window = ObsTerm(
            func=mdp.ref_hand_window, params={"horizon": REF_HORIZON_K}
        )
        ref_obj_window = ObsTerm(
            func=mdp.ref_obj_window, params={"horizon": REF_HORIZON_K}
        )
        t_norm = ObsTerm(func=mdp.ref_normalised_time)
        last_action = ObsTerm(func=mdp.last_action)
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        obj_pose_ref_now = ObsTerm(func=mdp.ref_obj_pose_now)
        enable_corruption = False
        concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# ── Rewards ──────────────────────────────────────────────────────────────────
@configclass
class RewardsCfg:
    obj_pos_track = RewTerm(func=mdp.imitation_obj_pos_l1, weight=1.0)
    obj_rot_track = RewTerm(func=mdp.imitation_obj_rot, weight=0.2)
    terminal_pos = RewTerm(
        func=mdp.terminal_obj_pos, weight=10.0, params={"sigma2_inv": 25.0}
    )
    terminal_rot = RewTerm(
        func=mdp.terminal_obj_rot, weight=2.0, params={"sigma2_inv": 1.0}
    )
    arm_pos_reg = RewTerm(
        func=mdp.imitation_arm_pos_l1,
        weight=0.1,
        params={"body_offset_pos": EE_OFFSET},
    )
    hand_reg = RewTerm(func=mdp.imitation_hand_l1, weight=0.1)
    residual_l2 = RewTerm(func=mdp.residual_l2, weight=-1e-2)
    alive = RewTerm(func=mdp.is_alive, weight=0.01)


# ── Terminations ─────────────────────────────────────────────────────────────
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.demo_time_out, time_out=True)
    object_deviated = DoneTerm(
        func=mdp.object_deviation_term, params={"max_err": 0.15}
    )


# ── Events ───────────────────────────────────────────────────────────────────
@configclass
class EventCfg:
    reset_to_demo_t0 = EventTerm(func=mdp.reset_to_demo_t0, mode="reset")


# ── Env ──────────────────────────────────────────────────────────────────────
@configclass
class EgoverseEnvCfg(ManagerBasedRLEnvCfg):
    scene: EgoverseSceneCfg = EgoverseSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=False
    )
    # 50 Hz control: sim.dt = 1/100 s, decimation = 2 -> per-control = 1/50 s.
    decimation: int = 2
    is_finite_horizon: bool = True

    # ── Per-demo configuration (set by train.py before construction) ──
    # Path to a <stem>_kinematic_replay.npz exported by dataset_replay.
    kinematic_npz: str = ""
    h5_fps: float = H5_FPS
    episode_length_s: float = 30.0  # overridden once demo length is known

    # Frame window into the demo. ``end_frame = -1`` means "to the end".
    start_frame: int = 0
    end_frame: int = 500

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=2,
        physics_material=RigidBodyMaterialCfg(
            static_friction=0.9, dynamic_friction=0.6
        ),
        physx=PhysxCfg(
            bounce_threshold_velocity=0.2,
            gpu_max_rigid_contact_count=2**20,
            gpu_max_rigid_patch_count=2**23,
        ),
    )
    # Third-person viewer angled at the right table cell (where the robot
    # sits). Coordinates match the egoverse mount.
    viewer: ViewerCfg = ViewerCfg(
        eye=(0.6, 0.6, 1.6),
        lookat=(-0.24, -0.35, 0.85),
        resolution=(720, 720),
    )

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
