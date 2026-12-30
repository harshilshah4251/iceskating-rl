"""Pollen Robotics' Microduck, from its MuJoCo model in pollen-robotics/microduck_rl.

Run ``python scripts/fetch_microduck.py`` once to download the model into ``model/``.
"""

from pathlib import Path

from ..base import BladeMount, CameraMount, RobotModule

MODEL = Path(__file__).resolve().parent / "model" / "robot_groundcontact.xml"

LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
HEAD = ("neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth")

STAND = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": -0.08726646259971647,
    "left_hip_pitch": -0.457924,
    "left_knee": -0.004940,
    "left_ankle": 0.452984,
    "neck_pitch": 0.3490658503988659,
    "head_pitch": 0.3490658503988659,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "mouth": 0.0,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.08726646259971647,
    "right_hip_pitch": 0.457924,
    "right_knee": 0.004940,
    "right_ankle": -0.452984,
}
"""The STAND keyframe of Pollen's scene_walk.xml [rad]."""

ROBOT = RobotModule(
    name="microduck",
    model_path=str(MODEL),
    root_body="trunk_base",
    # Blade centres 10 mm under the middle of each sole in the STAND pose, level, pointing forward (+x).
    mounts=(
        BladeMount("ankle_left", ((-0.006, -0.03374, -0.01223), (0.0, 0.0, 0.73728, 0.67559))),
        BladeMount("ankle_right", ((-0.00565, 0.03375, -0.01229), (0.0, 0.0, 0.73728, -0.67559))),
    ),
    sole_height=0.1272,
    action_joints=(*(f"left_{j}" for j in LEG), *HEAD, *(f"right_{j}" for j in LEG)),
    mirror={
        **{f"{a}_{j}": (f"{b}_{j}", -1.0) for a, b in (("left", "right"), ("right", "left")) for j in LEG},
        "neck_pitch": ("neck_pitch", 1.0),
        "head_pitch": ("head_pitch", 1.0),
        "head_yaw": ("head_yaw", -1.0),
        "head_roll": ("head_roll", -1.0),
        "mouth": ("mouth", 1.0),
    },
    blade={"length": 0.08},
    stand=STAND,
    camera=CameraMount("bottom_head_shell", ((0.0, -0.0156, -0.0584), (0.0, 0.0, -0.21644, 0.9763))),
    timestep=0.002,
    source="pollen-robotics/microduck_rl @ 5cb94acc, src/mjlab_microduck/robot/microduck/robot_groundcontact.xml",
    licence="Code Apache 2.0; 3D models CC BY-NC-SA 4.0 (Pollen Robotics): non-commercial use, with attribution",
)
