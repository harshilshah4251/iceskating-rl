"""Pollen Robotics' Microduck, from its MuJoCo model in pollen-robotics/microduck_rl.

Run ``python scripts/fetch_microduck.py`` once to download the model into ``model/``.

The Microduck is a small two-legged robot: about 0.82 kg and 25 cm tall, with 15 motors
(5 per leg, 4 in the neck and head, 1 for the mouth).
"""

from pathlib import Path

from ..base import BladeMount, CameraMount, RobotModule

# robot_groundcontact.xml has collision shapes on every part that can touch the floor. We need that, so a duck that
# falls lands on the ice. (Pollen's robot_walk.xml only has shapes on the feet, so a fallen duck sank through.)
MODEL = Path(__file__).resolve().parent / "model" / "robot_groundcontact.xml"

# Joint names. Each leg has the same five joints, named left_... and right_...:
#   hip_yaw   turns the leg about the vertical (toes in or out)
#   hip_roll  swings the leg out to the side
#   hip_pitch swings the leg forward and back
#   knee      bends the knee
#   ankle     tips the foot toe-up or toe-down
LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
HEAD = ("neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth")

# Left and right legs have opposite signs (for example hip_roll -0.087 and +0.087), because the joints are mirror
# images: the same angle on both sides would bend the legs the same way, not symmetrically.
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
    # How these numbers were found: put the duck in the STAND pose, find the lowest points of each sole mesh,
    # place the blade 10 mm below their middle, then express that place in the ankle body's own frame.
    # They match SkiLab's Microduck ski mounts: same rotation, offset by our 10 mm holder.
    mounts=(
        BladeMount("ankle_left", ((-0.006, -0.03374, -0.01223), (0.0, 0.0, 0.73728, 0.67559))),
        BladeMount("ankle_right", ((-0.00565, 0.03375, -0.01229), (0.0, 0.0, 0.73728, -0.67559))),
    ),
    # Trunk height above the blade edges when standing: 0.12 m (Pollen's stand height) minus the 2.8 mm the soles
    # sit above the floor there, plus the 10 mm holder.
    sole_height=0.1272,
    action_joints=(*(f"left_{j}" for j in LEG), *HEAD, *(f"right_{j}" for j in LEG)),
    # Mirror map: what each joint becomes when you flip the robot left to right.
    #   Leg joints swap sides and flip sign (left_knee <-> right_knee, times -1).
    #   Middle joints stay; joints that turn or tip sideways (yaw, roll) flip sign, the others do not.
    mirror={
        **{f"{a}_{j}": (f"{b}_{j}", -1.0) for a, b in (("left", "right"), ("right", "left")) for j in LEG},
        "neck_pitch": ("neck_pitch", 1.0),
        "head_pitch": ("head_pitch", 1.0),
        "head_yaw": ("head_yaw", -1.0),
        "head_roll": ("head_roll", -1.0),
        "mouth": ("mouth", 1.0),
    },
    # 8 cm blades: about 1.6 times the 4.9 cm sole, for front-to-back support.
    # slip_speed 0.15, not the default 0.05: the grip pushes on the light foot first, not the whole duck. With 0.05
    # the sideways force flipped sign on about 90% of physics steps (chatter). 0.15 stops it; tests/test_skater.py checks.
    blade={"length": 0.08, "slip_speed": 0.15},
    stand=STAND,
    head_joints=HEAD,  # neck_pitch, head_pitch, head_yaw, head_roll, mouth
    # Our own head camera, looking forward and 25 degrees down. (Pollen's head_camera points backward in STAND.)
    camera=CameraMount("bottom_head_shell", ((0.0, -0.0156, -0.0584), (0.0, 0.0, -0.21644, 0.9763))),
    timestep=0.002,  # 2 ms, 500 steps per second: the step Pollen tunes the duck for
    source="pollen-robotics/microduck_rl @ 5cb94acc, src/mjlab_microduck/robot/microduck/robot_groundcontact.xml",
    licence="Code Apache 2.0; 3D models CC BY-NC-SA 4.0 (Pollen Robotics): non-commercial use, with attribution",
)
