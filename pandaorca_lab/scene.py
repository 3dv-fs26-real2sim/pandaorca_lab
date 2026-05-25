"""Shared scene geometry for the pandaorca tasks.

The table is identical across rigs (a single combined cuboid, 1.0 × 1.4 m,
top at z = 0.75 m — matching ``dataset_replay``'s ``TableConfig`` defaults).
The robot mount and surrounding furniture differ per rig: egoverse is an open
desk, maple adds three collision walls (a U opening toward −X, no AprilTag).

These helpers return Isaac Lab cfg instances so each task's scene class can
assign them as class attributes.
"""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg  # noqa: F401  (re-export convenience)

from pandaorca_lab.robot import PANDAORCA_CFG


# Assets ship inside the package (pandaorca_lab/assets/), so the lab is
# self-contained: the robot USD sits at the top level and object USDs live in
# assets/objects/ — generate new ones with scripts/convert_object_to_usd.py.
ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
OBJECTS_DIR = ASSETS_DIR / "objects"
DUCK_USD = str(OBJECTS_DIR / "duck.usd")


# ── Table (single combined cuboid) ───────────────────────────────────────────
# dataset_replay TableConfig: two 1.0 (X) × 0.7 (Y) cells along Y → combined
# 1.0 × 1.4 m surface, top at z = 0.75, thickness 0.05 m (centre at z = 0.725).
TABLE_TOP_Z = 0.75
TABLE_THICKNESS = 0.05
TABLE_SIZE_XYZ = (1.0, 1.4, TABLE_THICKNESS)
TABLE_CENTRE_XYZ = (0.0, 0.0, TABLE_TOP_Z - TABLE_THICKNESS / 2.0)

# X / Y extents of the combined surface (used to place the maple walls).
TABLE_X_EXTENT = (-0.5, 0.5)
TABLE_Y_EXTENT = (-0.7, 0.7)

# The orcav1b USD has a non-trivial internal translate on /Root; the wrapper
# transform must subtract it so panda_link0 (not /Root) lands at the mount.
PANDA_LINK0_LOCAL_TRANSLATE = (
    -0.007610592991113663,
    -0.00026992621133103967,
    -0.4760153889656067,
)

# Per-rig robot mount (panda_link0 origin in env-local world frame). Both
# values come from dataset_replay overlay comparisons.
EGOVERSE_MOUNT_XYZ = (-0.246, -0.350, 0.75)
MAPLE_MOUNT_XYZ = (-0.255, -0.350, 0.75)

# Maple walls: U-shape opening toward −X, spanning the combined table edges.
WALL_THICKNESS = 0.02
WALL_HEIGHT = 1.0


def robot_init_pos(mount_xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    """Wrapper-Xform position that lands panda_link0's origin at ``mount_xyz``."""
    return tuple(m - i for m, i in zip(mount_xyz, PANDA_LINK0_LOCAL_TRANSLATE))


def ground_cfg() -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, 0.0]),
        spawn=sim_utils.GroundPlaneCfg(),
    )


def dome_light_cfg() -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=3000.0,
            color=(0.75, 0.75, 0.75),
            visible_in_primary_ray=False,
        ),
    )


def table_cfg(prim_path: str = "/World/envs/env_.*/Table") -> AssetBaseCfg:
    """Combined table top — 1.0 (X) × 1.4 (Y) × 0.05 m, top at z = 0.75.

    Plain gray, no texture, static collision geometry.
    """
    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE_XYZ,
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.40, 0.25), metallic=0.0, roughness=0.7
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_CENTRE_XYZ),
    )


def robot_cfg(
    mount_xyz: tuple[float, float, float],
    prim_path: str = "/World/envs/env_.*/Robot",
):
    """Mount the shared pandaorca articulation at ``mount_xyz``."""
    return PANDAORCA_CFG.replace(
        prim_path=prim_path,
        init_state=PANDAORCA_CFG.init_state.replace(pos=robot_init_pos(mount_xyz)),
    )


def _wall_cfg(prim_path, size, centre) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.6, 0.6, 0.62), metallic=0.0, roughness=0.9
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=centre),
    )


def wall_cfgs(prim_root: str = "/World/envs/env_.*") -> dict[str, AssetBaseCfg]:
    """The three maple walls (back at +X, left at +Y, right at −Y).

    Static collision cuboids spanning the combined-table edges, each rising
    ``WALL_HEIGHT`` above the table top. No AprilTag (cosmetic-only on the
    real rig, omitted here).
    """
    x0, x1 = TABLE_X_EXTENT
    y0, y1 = TABLE_Y_EXTENT
    z_centre = TABLE_TOP_Z + WALL_HEIGHT / 2.0
    x_span = x1 - x0
    y_span = y1 - y0
    t = WALL_THICKNESS
    return {
        "wall_back": _wall_cfg(
            f"{prim_root}/WallBack",
            size=(t, y_span + 2 * t, WALL_HEIGHT),
            centre=(x1 + t / 2.0, 0.0, z_centre),
        ),
        "wall_left": _wall_cfg(
            f"{prim_root}/WallLeft",
            size=(x_span, t, WALL_HEIGHT),
            centre=(0.0, y1 + t / 2.0, z_centre),
        ),
        "wall_right": _wall_cfg(
            f"{prim_root}/WallRight",
            size=(x_span, t, WALL_HEIGHT),
            centre=(0.0, y0 - t / 2.0, z_centre),
        ),
    }
