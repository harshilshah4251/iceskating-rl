#!/bin/bash
# Rerun glide and push with the fixes: legs only (hold_head), rewards along the duck's own heading (own_heading),
# the fast compiled blade force, and 32 ducks at once.
#   stand_legs_v1 (reused: stand has no forward or sideways reward)  ->  glide_legs_v2  ->  push_legs_v2
#
#   setsid nohup scripts/train_chain_v2.sh > runs/chain_v2.out 2>&1 < /dev/null &
#   tail -f runs/chain_v2.out
set -e
cd "$(dirname "$0")/.."
PY=~/robotics/rl-lab/.venv/bin/python
export OMP_NUM_THREADS=1
ENVS=32

echo "glide_legs_v2 start $(date -u)"
$PY scripts/train.py --task glide --hold-head --own-heading --init stand_legs_v1 --envs $ENVS --steps 1500000 --run glide_legs_v2
$PY scripts/play.py --task glide --run glide_legs_v2 --tries 20 --video ~/robotics/rl-lab/videos/duck_glide_legs_v2.mp4

echo "push_legs_v2 start $(date -u)"
$PY scripts/train.py --task push --hold-head --own-heading --init glide_legs_v2 --envs $ENVS --steps 5000000 --run push_legs_v2
$PY scripts/play.py --task push --run push_legs_v2 --tries 20 --video ~/robotics/rl-lab/videos/duck_push_legs_v2.mp4

$PY ~/robotics/rl-lab/scripts/publish_videos.py
echo "done $(date -u)"
