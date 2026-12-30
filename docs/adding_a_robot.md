# Adding a robot

A robot is a `RobotModule` (`skatelab/robots/base.py`) on top of its own MuJoCo XML file, which SkateLab never edits.
`skatelab.sim.build_skater` loads the file, fixes a blade under each foot, adds a head camera and places the robot on
the rink.

| Field | Meaning |
|---|---|
| `model_path` | The robot's MuJoCo XML. Use a variant with collision shapes on every part that can touch the floor. |
| `root_body` | The body whose pose and velocity the task observes. |
| `mounts` | One `BladeMount` per blade: the foot body and the blade-edge centre in that body's frame. Left blade first. |
| `sole_height` | Height of the root body above the blade edges when standing. |
| `action_joints` | Joints the policy drives. |
| `mirror` | Each action joint's left-right counterpart and sign. Empty disables mirrored training. |
| `blade` | `BladeContactCfg` fields that suit the robot's size, e.g. `length`. |
| `stand` | Standing joint angles. |
| `camera` | Head camera body and pose; MuJoCo cameras look along their own `-z`. |
| `timestep` | Physics step the robot model is tuned for. |

## Finding the mounts

Put the robot in its standing pose, find the lowest points of each sole mesh, and place the blade edge
`holder_height` below their centre, level and pointing forward. Express that pose in the foot body's frame.

## Checks

`tests/test_skater.py` checks, for the Microduck:

- the blade edges sit at the sink depth and the soles a holder height above them;
- the blades are level, point forward and mirror each other;
- the blades carry the robot's whole weight once it settles;
- the head camera looks forward and down.

Call `module.validate()` to catch inconsistent modules before training.
