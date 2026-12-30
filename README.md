# iceskating-rl

Blade-ice contact physics and skating skills for legged robots in MuJoCo.

The layout and test habits follow [SkiLab](https://github.com/ganatrask/SkiLab) (BSD 3-Clause). The code here is new.

## Status

| Part | State |
|---|---|
| Blade-ice contact force (`skatelab/physics`) | Built, tested against hand formulas |
| Force inside MuJoCo (`skatelab/sim`) | Built, matches the PyTorch reference |
| Robot module interface (`skatelab/robots`) | Built |
| Microduck on blades (`skatelab/robots/microduck`, `skatelab/sim/skater.py`) | Built; stands on blades with no policy for about 0.6 s, then falls |
| Outdoor rink scene and video extras (`skatelab/sim/rink.py`, `skatelab/sim/visuals.py`) | Built |
| Tasks, rewards, commands (`skatelab/tasks`) | Not built |
| Training and evaluation scripts | Not built |

## Requirements

Python 3.10 or newer, no GPU needed. MuJoCo, PyTorch and NumPy.

## Installation

```
git clone <this repo>
cd iceskating-rl
uv pip install -e ".[test]"
```

## Quick start

```
python scripts/fetch_microduck.py   # download the Microduck model (not stored here, see Licence)
python -m pytest
python scripts/glide_check.py       # blade glides at the hand-math rate, and does not slip sideways
python scripts/render_rink.py       # still pictures of the rink
python scripts/render_skater.py     # the Microduck on blades, with blade marks, head camera and labels
```

Rendering needs no screen: the scripts set `MUJOCO_GL=egl`.

## Licence

The Microduck model is Pollen Robotics' (pollen-robotics/microduck_rl, pinned in `scripts/fetch_microduck.py`).
Its code is Apache 2.0 and its 3D models are CC BY-NC-SA 4.0: non-commercial use only, with attribution, and changes
shared under the same licence.

## Layout

```
skatelab/
  physics/    contact force (PyTorch reference), ice surfaces, terrain
  sim/        blade force inside MuJoCo, test scenes
  robots/     robot module interface
  tasks/      environment, rewards, commands (to build)
scripts/      checks and later training and evaluation
tests/        physics, MuJoCo scene and robot module tests
docs/         physics, adding a robot, tasks
```

## Documentation

- [Contact physics](docs/physics.md)
- [Adding a robot](docs/adding_a_robot.md)
- [Tasks](docs/tasks.md)
