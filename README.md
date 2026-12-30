# iceskating-rl

Blade-ice contact physics and skating skills for legged robots in MuJoCo.

The layout and test habits follow [SkiLab](https://github.com/ganatrask/SkiLab) (BSD 3-Clause). The code here is new.

## Status

| Part | State |
|---|---|
| Blade-ice contact force (`skatelab/physics`) | Built, tested against hand formulas |
| Force inside MuJoCo (`skatelab/sim`) | Built, matches the PyTorch reference |
| Robot module interface (`skatelab/robots`) | Built |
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
python scripts/glide_check.py     # blade glides at the hand-math rate, and does not slip sideways
python -m pytest
```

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
