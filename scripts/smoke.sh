#!/bin/bash
# Quick check before a long run: the same training settings on 2 ducks for 20,480 decisions (about 2 min).
# It fails if the training health guard trips (PPO's update is broken) or scoring crashes, and prints PPO's step
# size so it can be compared with a healthy run (approx_kl about 0.01-0.05, clip_fraction under 0.3).
#
#   scripts/smoke.sh push --hold-head --own-heading --gait-period 1.0 --mirror --init stand_legs_v1
#
# Arguments: TASK, then any train.py options except --run, --envs and --steps.
set -e
TASK=$1
shift
cd "$(dirname "$0")/.."
[ -f .env.local ] && source .env.local
PY=${PYTHON:-python}
RUN=smoke_$TASK
export OMP_NUM_THREADS=1
$PY scripts/train.py --task "$TASK" --run "$RUN" --envs 2 --steps 20480 "$@" > "runs/$RUN.log" 2>&1 || {
    tail -5 "runs/$RUN.log"; echo "SMOKE FAILED: training"; exit 1; }
echo "PPO step size, last 3 rounds:"
grep -E "approx_kl|clip_fraction|ep_rew_mean" "runs/$RUN.log" | tail -9
$PY scripts/play.py --task "$TASK" --run "$RUN" --tries 2 --video "runs/$RUN.mp4" | tail -6 || {
    echo "SMOKE FAILED: scoring"; exit 1; }
echo "SMOKE OK"
