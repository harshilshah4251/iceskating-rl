# iceskating-rl

A small two-legged robot learns to ice skate in MuJoCo, with reinforcement learning, on a CPU.

![The Microduck skating 20 s down the rink with alternating one-leg glides](docs/media/duck_rink_20s.gif)

*The trained policy `stroke_still_v8`: it starts almost still, then glides on one blade while the other foot lifts,
and the feet take turns. 20 s, 13.3 m, inside the rink.*

![The Microduck skates, then stops when told to](docs/media/duck_skate_stop_20s.gif)

*`stop_v5`: it skates with alternating strokes, gets the stop command at 9 s, brakes from 0.76 m/s in 1.8 s and stands
still.*

The robot is Pollen Robotics' Microduck with an 80 mm blade under each foot. The blade-ice force is written from
scratch: the ice lets a blade slide freely along its length and resists any sideways slip. PPO (Stable-Baselines3)
trains the robot to stand, glide and push.

The project idea and the layout come from [SkiLab](https://github.com/ganatrask/SkiLab) (BSD 3-Clause). The code
here is new. The story of the build, with every blocker and fix, is in the [project journal](docs/journal.md).

## Results so far

Scored on 20 tries of 10 s each (unless noted), with random pushes, on runs trained here.

| Run | Task | Result |
|---|---|---|
| `stand_v2` | stand | 20 / 20 stayed up, reward 1245.6 (hand-written ankle rule: 1195.8) |
| `glide_v1` | glide | 8.88 m travelled |
| `push_legs_v2` | push | 0.75 m/s, but the path curved 128 degrees |
| `push_stroke_v2` | push, stroke rewards | 1.04 m/s, 8.51 m, turned 33 degrees, but a foot was off the ice only 1% of the time |
| `stroke_beat_v2` | push, 1 s stroke clock, one-side mode | 19 / 20 up, feet take turns 78%, 0.77 m/s, but from a 0.5-1.5 m/s start |
| `stroke_still_v8` | push from 0-0.5 m/s, 1.2 s clock, thrust and edge terms | 20 / 20 up, feet take turns 97%, 0.70 m/s, turned 19 degrees |
| `stop_v5` | skate, then a stop command at a random 5-9 s (14 s tries) | 17 / 20 up (20 / 20 without random side pushes), feet take turns 87%, stops from 0.56 m/s in 1.48 s |

`stroke_still_v8` skates with alternating strokes from almost still: one blade glides while the other foot lifts,
and the feet take turns on a 1.2 s beat. The path from the first stroke run to it is in the [journal](docs/journal.md).

## Requirements

- Python 3.10 or newer. Tested with Python 3.12, MuJoCo 4.2, PyTorch 2.16, Stable-Baselines3 2.9.
- No GPU. Linux or macOS. Rendering works without a screen (`MUJOCO_GL=egl`, set by the scripts).
- Memory: about 1 GB for each simulated robot during training. The default 12 robots need about 13 GB.

## Setup

```
git clone https://github.com/harshilshah4251/iceskating-rl.git
cd iceskating-rl
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
python scripts/fetch_microduck.py   # downloads the robot model (not stored here, see Licence)
python -m pytest                    # 66 tests, about 15 s
```

## Quick look

```
python scripts/glide_check.py       # a blade glides at the hand-math rate and does not slip sideways
python scripts/render_rink.py       # still pictures of the rink
python scripts/render_skater.py     # the robot on blades with no policy: it falls after about 0.6 s
```

Pictures and videos go to `videos/`. Set `VIDEO_DIR` to put them somewhere else.

## Train and score

Training takes about an hour for 5 million decisions on 12 CPU cores. Run it detached, so it keeps going when the
terminal closes:

```
setsid nohup scripts/train_and_score.sh stand stand_v2 --steps 1500000 < /dev/null > /dev/null 2>&1 &
setsid nohup scripts/train_and_score.sh push my_push --init stand_v2 --steps 5000000 < /dev/null > /dev/null 2>&1 &
tail -f runs/my_push.out
```

`train_and_score.sh TASK RUN [train.py options]` trains, then scores 20 tries against two baselines (no action, and
the hand-written ankle rule), then saves `videos/duck_RUN.mp4`. The trained policy goes to `runs/RUN/`.

Useful `train.py` options:

| Option | Meaning |
|---|---|
| `--init RUN` | start from an earlier run instead of from zero |
| `--envs N` | robots simulated at once, one process each (default 12) |
| `--steps N` | total decisions to learn from |
| `--hold-head` | hold the neck and head still; the policy drives the 10 leg motors only |
| `--own-heading` | measure forward and sideways along the robot's own heading |
| `--stroke` | push task: reward real strokes (lift, take turns, glide on one blade) |
| `--mirror` | also learn from the left-right mirror of every decision |

`scripts/train_stroke.sh RUN INIT [options]` is the stroke push run with the settings used here.

Score or film a finished run again:

```
python scripts/play.py --task push --run my_push --tries 20
```

Optional settings for the shell scripts, from the environment or a `.env.local` file in the repo root (ignored by
git): `PYTHON` (the Python to use), `VIDEO_DIR`, and `AFTER_SCORE` (a command to run after scoring).

## Layout

```
skatelab/
  physics/    blade-ice force (PyTorch reference and compiled Numba copy), ice surfaces, terrain
  sim/        the force inside MuJoCo, the rink, the robot on blades, video extras
  robots/     robot module interface, Microduck
  tasks/      stand, glide and push environments, rewards, mirror training
scripts/      fetch the model, train, score, render
tests/        physics, scene, robot and task tests
docs/         physics, tasks, adding a robot, project journal
```

## Documentation

- [Project journal](docs/journal.md): what we found, what blocked us, how we fixed it
- [Contact physics](docs/physics.md)
- [Tasks and rewards](docs/tasks.md)
- [Adding a robot](docs/adding_a_robot.md)

## Licence

The code in this repository is MIT, see [LICENSE](LICENSE).

The Microduck model is Pollen Robotics' ([pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl),
commit pinned in `scripts/fetch_microduck.py`). It is not stored here. Its code is Apache 2.0. Its 3D models are
CC BY-NC-SA 4.0: non-commercial use only, with attribution, and changes shared under the same licence. Videos of the
robot carry that licence too.

Thanks to [SkiLab](https://github.com/ganatrask/SkiLab) (BSD 3-Clause) for the idea and the structure.
