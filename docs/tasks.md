# Tasks

All tasks share the same 51 inputs and 15 actions, so each can start from the policy trained on the one before.

## Built

| Task | File | Start speed | Goal |
|---|---|---|---|
| stand | `skatelab/tasks/stand.py` | 0 | Stay up through random pushes |
| glide | `skatelab/tasks/skate.py` | 0.5-1.5 m/s | Stay up, go straight, do not brake |
| push | `skatelab/tasks/skate.py` | 0-0.3 m/s | Make your own speed; reward gliding on one blade |

## Planned

1. Steer: a commanded heading and speed, changed every 4-8 s; a quarter of the commands are stops.
   New inputs: heading error and target speed (51 -> 53).
2. Circles: a commanded turn rate. New input: target turn rate.
3. Rink laps: stay inside the rink. Today the boards are pictures only, and no input or reward knows about the rink,
   so gliding ducks leave it (centre to end boards is 9 m; the glide policy covers about 9 m in 10 s).
   New input: distance and direction to the nearest board. Leaving the ice ends the try like a fall
   ("invisible fence") first; solid boards with collision shapes later.
4. Random ice: draw glide, grip and hardness from the `smooth` and `scratched` presets each try, and test on ice the
   policy has not seen.
5. Lean to turn: make grip and the blade's path depend on edge angle, as SkiLab's sidecut does for skis.
