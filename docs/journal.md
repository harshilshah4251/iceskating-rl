# Project journal: teaching a small robot to ice skate

Notes for a later blog post: what we built, what broke, how we found out, and how we fixed it. Numbers are the ones
measured in this project unless marked as an estimate.

## The goal

Teach Pollen Robotics' Microduck, a 0.82 kg, 25 cm two-legged robot, to ice skate in simulation with reinforcement
learning (RL), on an ordinary CPU machine with no GPU. Inspired by SkiLab (ski-snow physics for legged robots in
Isaac Lab), but rebuilt from scratch in MuJoCo, with our own blade-ice physics.

## Setup

- Machine: 64-core aarch64 Linux desktop, no GPU, shared with other work. Rendering headless with `MUJOCO_GL=egl`.
- Stack: MuJoCo 4.2 (physics and pictures), Gymnasium (task interface), Stable-Baselines3 PPO (learning), PyTorch,
  Numba.
- SkiLab itself could not run here: it needs Isaac Lab and an NVIDIA GPU. Its physics tests ran on CPU (65 passed),
  and its force code served as the model for ours.

## Part 1: blade-ice physics

### The force law

A blade is 9 sample points in a row. Each point under the ice gets three forces:

| Force | Formula | Job |
|---|---|---|
| Support | `k x depth - c x speed into the ice`, never below 0 | Holds the robot up |
| Glide | `-0.01 x support x tanh(speed along / slip)` | Lets it slide |
| Grip | `-1.5 x support x tanh(speed across / slip)` | Stops sideways sliding |

The `tanh` smooths friction near zero speed. Without it, friction flips direction every step and the blade buzzes.

### Checked against hand maths before anything else

- Glide: a blade from 2 m/s should slow at `0.01 x 9.81 = 0.098 m/s^2`, giving 1.019 m/s after 10 s. Simulated: 1.019.
- Grip: a 0.5 m/s sideways slide dies to 0.0002 m/s within 0.05 s.
- Energy never grows; a straight blade stays straight.

### Blockers and fixes

| Problem | How we found it | Fix |
|---|---|---|
| Grip 5 chattered on the test blade | Sideways speed stuck at 0.12 m/s | Stability limit: `grip x g / slip x dt` must stay below about 2. Grip 1.5 at a 5 ms step gives 1.5 |
| Ice stiffness copied from SkiLab without checking mass | A 70 kg skater would sink 17.5 cm | Size it: `k = m g / sink`. 2 mm sink for the 0.821 kg duck is 4027 N/m |
| Damping sized for 0.05 kg, not the real load | Blade overshot 57% after being set down | Damping from the real mass: overshoot 1.2% |
| Blade drifted 3.8 m/s sideways in MuJoCo | The PyTorch-only test passed; the MuJoCo test failed | MuJoCo handed back positions from the previous step. Refresh kinematics before computing the force |

Lesson: a test against a hand formula catches what reading the code does not.

## Part 2: the robot and the scene

| Problem | Fix |
|---|---|
| Which robot? | The Microduck itself has an official MuJoCo model, and matches SkiLab's robot |
| Blade mounts | Measured from the sole meshes in the standing pose. They match SkiLab's mount rotation exactly |
| A fallen duck sank through the ice | The walk model has collision shapes on the feet only. Use `robot_groundcontact.xml` plus a hidden fall floor |
| Pollen's head camera points backward in the standing pose | Add our own camera, looking forward and 25 degrees down |
| Rink boards stuck out and corners were stepped | MuJoCo's default angle unit is degrees. Set `<compiler angle="radian"/>` |
| Rink lines flickered into dashes | Two flat shapes at the same height ("z-fighting"). Give each layer its own height |
| Window texture stretched over whole buildings | Box faces ignore `texuniform`. One material per building, sized to fit |
| Blotchy ice | MuJoCo draws mirror shine only on planes; the rounded ice is boxes and discs. Turn shine off |
| Blocky shadows | The shadow area is sized by the whole model (a 140 m city). Set `<statistic extent>` by hand |

## Part 3: why the robot falls, and a baseline

With no policy, the duck falls forward at 0.58 s, even standing still. Measured: the body centre moves from 5 mm
behind the blade middle to 61 mm ahead, past the 40 mm blade tip.

Why: the motors act as weak springs (0.55 N m per radian per ankle). Gravity tips the duck harder,
`0.845 kg x 9.81 x 0.14 m = 1.16 N m per radian`, than two ankles push back, about 1.1 N m per radian.

A one-line rule, `ankle target = stand angle + 2 x forward lean`, keeps it standing for 10 s. We kept this "ankle
rule" as the baseline every policy must beat. It later caught a failed training run.

## Part 4: the grip chatter that looked like uneven weight

At rest, the blades seemed to carry 3.3 N and 5.0 N. Averaged over time, they carried 4.12 N and 4.16 N: equal.
The single readings came from a sideways force flipping sign on 89-93% of physics steps.

Why: the grip pushes first on a light foot held by weak motors, not on the whole duck. A strong damper on a small
mass overshoots each step. The rate per step is `dt x grip x load / (slip x mass)`; above about 2 it chatters.

Fix: `slip_speed` 0.15 instead of 0.05 for the duck. Sign flips: 0%. Cost: the softer grip lets the legs creep
apart slowly while standing. A test now fails if the sideways force flips on more than 5% of steps.

## Part 5: training

### Words

| Word | Size |
|---|---|
| Physics step | 2 ms |
| Decision | 20 ms = 10 physics steps; motor targets held fixed |
| Try | Up to 500 decisions (10 s) |
| Round | ducks x 256 decisions, then one PPO update |

Rewards and the fall check run once per decision, after the 10 physics steps.

### Results

Scores are 20 tries on seeds the policy never trained on.

| Run | Motors | Result |
|---|---|---|
| Nothing | - | Falls at 0.6-0.7 s |
| Ankle rule | - | Stands 20/20; glide 6.2 m |
| stand_v2 | 15 | 20/20, reward 1245.6 vs ankle rule 1195.8 |
| stand_legs_v1 | 10 | 20/20, reward 1248.6: removing the head cost nothing |
| glide_v1 | 15 | 8.88 m, keeps 0.80 m/s |
| glide_legs_v1 / v2 | 10 | Worse than the ankle rule: turned off course, then braked |
| push_v1 | 15 | 5.07 m from almost still, 45% of moving time with one blade carrying 75% |
| push_legs_v2 | 10 | 0.75 m/s, but turned 128 degrees on average |
| push_stroke | 10 | First real foot lifts: 29% of moving time, but 45 of 46 on the left foot |
| push_stroke_v2 | 10 | Fastest, 1.04 m/s, but gave up lifting (1%) |

### Reward lessons

Most of the work was finding out what the reward really asked for.

1. **What the reward does not price, the policy uses freely.** The head nodded 17 degrees and the mouth swung 12
   degrees while gliding. Nothing cost them. Fix: hold the head still and drive only the 10 leg motors.
2. **Reward only what the policy can sense.** Glide paid for speed along the rink's x. The policy has no heading
   input, so it could not tell it had turned.
3. **Use the robot's own frame.** "Sideways" in the rink's frame punished gliding straight after a turn, so the duck
   learned to stop. Fix: measure forward and sideways along the duck's own heading.
4. **Removing a wrong rule does not add the right one.** With heading-frame rewards, direction became free, and the
   duck curved 128 degrees on average. Going where you are told needs its own term and input (the steer task).
5. **Break the reward into terms when a policy loses to a baseline.** The legs-only glide scored 2.698 per decision
   against the ankle rule's 2.815 on its own reward. So the reward was fine; training was stuck in the standing habit
   it started from.
6. **Reward the real motion, not a shortcut.** "One blade carries 75% of the weight" was met by quick weight shifts:
   80.7% of the time both blades were loaded, and a foot was lifted 0.1% of the time. Rewarding lift time ("feet air
   time", from legged-robot RL), clearance and a glide with the other foot up produced real 0.3 s lifts at 13 mm.
7. **Every term that pays for a thing needs the same condition.** Only lift time required the feet to take turns.
   Glide and clearance paid for any lifted foot, so the duck lifted its left foot 45 times out of 46, like a scooter.
8. **Make a reward much harder, and the policy may give up on it.** Once glide and clearance also required turns,
   lifting dropped to 1%, and the duck put everything into speed (1.04 m/s). Taking turns is a pattern, which random
   exploration rarely finds.

Next attempt: start from the policy that already lifts its left foot, and add mirror training (learn the left-right
flipped copy of every decision), so a left-foot skill also teaches the right foot.

## Part 6: speed and resources

| Problem | Fix |
|---|---|
| 24 ducks at about 1 GB each exceeded the chat session's memory limit, and the run was killed | Run training detached from the chat (`setsid nohup`) |
| A checkpoint could not be replayed | Save the input-scaling averages with each checkpoint (`save_vecnormalize=True`) |
| A run reported as "at 1.5 M decisions" had died 7 s after starting | The log line was the previous run's. Check the process and the run's own files, not just the last log line |
| Training was slow | Profiled first: the blade force was 90% of the time (6.07 of 6.71 ms per decision); MuJoCo itself 0.62 ms |
| PyTorch for 2 blades x 9 points | Fixed cost per call dominated. Plain NumPy: 180 us per call. Numba-compiled loop: 4.2 us |
| Result | 147 -> 929 decisions per second per core (6.3x). A test checks the fast force matches PyTorch within 1e-10 |
| Shared machine | One run at a time, at most 12 ducks (about 12 cores and 12 GB) |

## Part 7: real strokes, one problem at a time

Each row is one training run of 5 M decisions (about 1 h), scored on 20 tries of 10 s.

| Problem seen | Fix | Result |
|---|---|---|
| Mirror training: approx_kl near 100, 75% of samples clipped | Flipped copy gets its own old action chance from the policy; still breaks on a one-sided policy (approx_kl 7.7), so dropped | Health guard and a 2-minute smoke test now stop broken runs within minutes |
| The duck could not tell whose turn it was | Stroke clock input (sin, cos of a beat) | A beat to follow |
| Clock pay also paid a foot that stayed down | Pay only a real lift on the beat; fine a lift off the beat | - |
| All-or-nothing lift pay: 0% lifts | Smooth pay for weight share on the glide blade and for foot height; start moving, 6 s beat (one-leg glide) | 24% lifted |
| Spun in circles (117 deg) | Fine on drift from the start heading | 48 deg |
| 88% of lifts on one foot | One-side mode: the policy only learns one half of the beat; in the other half its inputs and actions are mirrored | 36 / 37 lifts, with no new training |
| 1 s beat, moving start | Train on from the one-leg glide | `stroke_beat_v2`: 19/20 up, feet take turns 78% |
| Jerky legs (action change 1.60 per decision) | Action filter 0.25 plus jerk fine | 0.97, 40% smoother. A 0.5 filter made the duck too slow to balance (12/20 up) |
| From almost still: marched in place, 0.17 m/s | Stroke pay grows with forward speed, full at 0.5 m/s | 0.32 m/s |
| No policy built speed; the 0.77 m/s was the start push | Stance pay only while the free foot is up, so the pushing blade carries weight; pay the ice's forward push (thrust) | 0.1 -> 0.59 m/s in 9 s |
| Falls: the gliding blade rolled to 30 deg and the wide boot touched the ice, near the foot swap | Fine on blade roll past 20 deg; a slower 1.2 s beat for a calmer swap | `stroke_still_v8`: 20/20 up, feet take turns 97%, 0.70 m/s, turned 19 deg |

Lessons: measure before fixing (each fix came from a probe); smooth rewards teach, all-or-nothing rewards hide the first
step; give the policy what it needs to know; build symmetry in; test small before a long run.

## Open problems

- Steadier speed: `stroke_still_v8` makes 0.70 m/s; the stroke could be longer and stronger.
- Heading input and a steer task; staying inside the rink (boards are pictures only).
- The lean of a blade does not change its path (no sidecut or rocker yet).
- Speed: the PPO update now runs on one core.
