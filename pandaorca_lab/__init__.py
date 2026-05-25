"""pandaorca_lab — Isaac Lab residual-PPO tracker for the ORCA-Franka pandaorca.

The robot (7-DoF Franka Panda arm + 17-DoF OrcaHand) and the residual-PPO
MDP are shared; two task modules differ only in scene + capture rate:

- ``tasks.egoverse_h5_tracker`` (``Pandaorca-Egoverse-H5Tracker-v0``):
  open-desk scene, 50 Hz (Aria capture). Full object tracker.
- ``tasks.maple_h5_tracker`` (``Pandaorca-Maple-H5Tracker-v0``):
  walled scene (OakD rig), 10 Hz. Scene + cfg skeleton; object tracking is
  not yet wired (no maple object-trajectory data exists at time of writing).

Demonstrations are consumed as ``<stem>_kinematic_replay.npz`` files exported
by the sibling ``dataset_replay`` project (see ``pandaorca_lab.replay_io`` and
the README). The package has no import-time dependency on ``dataset_replay``.
"""
