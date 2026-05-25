"""Offline: convert a mesh (OBJ/STL/…) to a flat USD via Isaac Lab's MeshConverter.

Generic asset-prep utility — not part of the lab's runtime. The converted USD
is written into ``pandaorca_lab/assets/objects/`` by default, where the env
configs reference it (e.g. the egoverse env spawns ``assets/objects/duck.usd``
via ``scene.DUCK_USD``). Once the USD exists the lab needs no source mesh.

The output bakes RigidBodyAPI + CollisionAPI (VHACD convex decomposition) +
mass into the USD so ``RigidObjectCfg`` can spawn it directly.

Examples::

    conda activate 3dv

    # Duck (Artec scan in mm → metres needs --scale 0.001; ~8.7 cm result)
    python scripts/convert_object_to_usd.py \\
        --obj dataset_replay/objects/duck/duck.obj \\
        --scale 0.001 --mass 0.05
    # -> pandaorca_lab/assets/objects/duck.usd

    # Any other object, custom name / output dir
    python scripts/convert_object_to_usd.py \\
        --obj /path/to/pan.obj --name pan.usd --scale 0.001 --mass 0.2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


# Package object-assets dir: pandaorca_lab/assets/objects/ (scripts/ is one
# level below the root).
DEFAULT_OUT_DIR = str(Path(__file__).resolve().parents[1] / "assets" / "objects")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--obj", required=True, help="source mesh (OBJ/STL/…)")
parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR,
                    help="output directory for the .usd (default pandaorca_lab/assets/objects)")
parser.add_argument("--name", default="",
                    help="output .usd file name (default <obj stem>.usd)")
parser.add_argument("--scale", type=float, default=1.0,
                    help="uniform scale applied at import (use 0.001 for mm meshes)")
parser.add_argument("--mass", type=float, default=0.1,
                    help="rigid-body mass in kg")
parser.add_argument("--max_convex_hulls", type=int, default=32,
                    help="VHACD max convex hulls (raise for concave objects)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app


import isaaclab.sim as sim_utils  # noqa: E402,F401
from isaaclab.sim.converters import MeshConverter, MeshConverterCfg  # noqa: E402
from isaaclab.sim.schemas import schemas_cfg  # noqa: E402


obj_path = Path(args.obj).resolve()
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
out_name = args.name or (obj_path.stem + ".usd")
s = float(args.scale)

cfg = MeshConverterCfg(
    asset_path=str(obj_path),
    usd_dir=str(out_dir),
    usd_file_name=out_name,
    force_usd_conversion=True,
    make_instanceable=False,
    scale=(s, s, s),
    # Bake RigidBodyAPI + CollisionAPI + mass so RigidObjectCfg can resolve
    # "/World/envs/env_.*/Object" at spawn time.
    rigid_props=schemas_cfg.RigidBodyPropertiesCfg(
        solver_position_iteration_count=12,
        solver_velocity_iteration_count=4,
    ),
    collision_props=schemas_cfg.CollisionPropertiesCfg(collision_enabled=True),
    # Convex decomposition (VHACD) for accurate collision around concavities.
    mesh_collision_props=schemas_cfg.ConvexDecompositionPropertiesCfg(
        max_convex_hulls=args.max_convex_hulls,
        voxel_resolution=500_000,
        shrink_wrap=True,
    ),
    mass_props=schemas_cfg.MassPropertiesCfg(mass=float(args.mass)),
)

converter = MeshConverter(cfg)
print(f"[convert_object_to_usd] wrote {converter.usd_path}")
app.close()
