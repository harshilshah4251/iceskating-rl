# Contact physics

Blades touch the ice only through SkateLab's contact force. The robot has no ground collider. The force is
computed in `skatelab/physics/contact.py` and applied to the blade bodies by `skatelab/sim/blade_force.py` before
every MuJoCo step.

The force must be evaluated on every physics step (5 ms).

## Force model

Each blade is sampled at `stations` points along its length. At every point below the ice surface:

- **Support** is a spring-damper along the ice normal, `k d - c v_n`, clamped so that it never pulls.
- **Glide** is Coulomb friction along the blade, `-mu_glide F_n tanh(v_t / v_slip)`.
- **Grip** is Coulomb friction across it, `-mu_grip F_n tanh(v_l / v_slip)`.

Both friction terms oppose the point's velocity, so friction can only remove energy.

The `tanh` smoothing makes friction fade below `slip_speed`. Without it, friction flips sign every step near zero
speed and the blade buzzes.

## Step size and grip

The sideways correction rate is `grip * load / (slip_speed * mass)`, where `mass` is what the grip pushes on first.
Multiplied by the step it must stay below about 2, or the sideways speed chatters instead of dying. With the 5 ms
step and `slip_speed` 0.05 m/s, a blade carrying its whole mass gives `1.5 * g / 0.05 * 0.005 = 1.5` and is stable.
Grip 5 gives 4.9 and chatters.

On a robot the grip pushes on a light foot held by weak motors, not on the whole robot, so the same numbers chatter.
The Microduck therefore uses `slip_speed` 0.15 m/s: at 0.05 its sideways blade force flipped sign on about 90% of
physics steps. The softer grip lets the legs creep apart slowly while standing (about 26 mm in 3 s).

## Parameters

`BladeContactCfg` (`skatelab/physics/contact.py`):

| Field | Default | Meaning |
|---|---|---|
| `length` | 0.25 m | Running length. Scale it to the robot. |
| `glide_friction` | 0.01 | Friction along the blade. |
| `grip` | 1.5 | Friction across the blade. |
| `stations` | 9 | Sample points along the blade. |
| `stiffness` | 4000 N/m | Ice stiffness per blade. Sinks the Microduck (0.821 kg) about 2 mm on one blade. |
| `damping` | 0.7 critical | Ice damping per blade, derived from `damping_mass`. |
| `damping_mass` | 0.821 kg | Mass one blade carries. Set it to the robot's mass. |
| `slip_speed` | 0.05 m/s | Width of the friction smoothing. |

## Sizing the ice for a robot

Size the ice for the whole robot on one blade, since a stroke puts all the weight on the gliding blade.
`BladeContactCfg.for_mass(mass, sink=0.002)` sets:

- `stiffness = mass * g / sink`, so the blade sinks `sink` metres;
- `damping_mass = mass`, so the damping is 0.7 of critical for that load.

The bounce frequency `sqrt(stiffness / mass) = sqrt(g / sink)` is then about 70 rad/s for every mass, so the 5 ms
step stays stable at any robot size.

| Robot | Mass | Stiffness |
|---|---|---|
| Microduck | 0.821 kg | 4027 N/m |
| ROBOTIS OP3 | 3.15 kg | 15451 N/m |
| Human-sized | 70 kg | 343350 N/m |

## Ice surfaces

`skatelab/physics/surface.py` defines per-episode ranges for glide, grip and hardness. The ranges are starting
points chosen by hand. They have not been fitted to measurements of real ice.

## Verification

`tests/test_contact.py` checks the reference implementation against:

- the glide rate `mu g` from a hand formula;
- sideways speed that dies and does not buzz;
- energy that never grows;
- a straight blade that stays straight;
- a 2 mm sink and a settle without a big bounce for the Microduck, the OP3 and a human-sized mass.

`tests/test_sim.py` checks that the MuJoCo scene gives the same glide rate and sideways decay.
These tests verify the code against its own equations. They say nothing about how closely the model matches real
ice.
