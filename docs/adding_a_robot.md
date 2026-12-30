# Adding a robot

A robot is a `RobotModule` (`skatelab/robots/base.py`) on top of its own MuJoCo XML file.

| Field | Meaning |
|---|---|
| `model_path` | The robot's MuJoCo XML. SkateLab never edits it. |
| `root_body` | The body whose pose and velocity the task observes. |
| `mounts` | One `BladeMount` per blade: the foot body and where the blade sits on it. Left blade first. |
| `sole_height` | Height of the root body above the blade edges when standing. |
| `action_joints` | Joints the policy drives. |
| `mirror` | Each action joint's left-right counterpart and sign. Empty disables mirrored training. |
| `blade` | `BladeContactCfg` fields that suit the robot's size. |

Call `module.validate()` to catch inconsistent modules before training.
