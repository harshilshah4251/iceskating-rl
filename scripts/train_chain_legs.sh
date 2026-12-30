#!/bin/bash
# Legs-only version: the neck, head and mouth are held at their standing angles, so the policy drives 10 leg motors.
#   stand_legs_v1 (fresh)  ->  glide_legs_v1  ->  push_legs_v1
# The network sizes change (36 inputs, 10 actions), so stand starts from a random network, not from stand_v2.
# Runs outside any chat session; every Python process exits when its part is done.
#
#   setsid nohup scripts/train_chain_legs.sh > runs/chain_legs.out 2>&1 < /dev/null &
#   tail -f runs/chain_legs.out
set -e
cd "$(dirname "$0")/.."
PY=~/robotics/rl-lab/.venv/bin/python
export OMP_NUM_THREADS=1

echo "stand_legs_v1 start $(date -u)"
$PY scripts/train.py --task stand --hold-head --steps 1500000 --run stand_legs_v1
$PY scripts/play.py --task stand --run stand_legs_v1 --tries 20 --video ~/robotics/rl-lab/videos/duck_stand_legs_policy.mp4

echo "glide_legs_v1 start $(date -u)"
$PY scripts/train.py --task glide --hold-head --init stand_legs_v1 --steps 1500000 --run glide_legs_v1
$PY scripts/play.py --task glide --run glide_legs_v1 --tries 20 --video ~/robotics/rl-lab/videos/duck_glide_legs_policy.mp4

echo "push_legs_v1 start $(date -u)"
$PY scripts/train.py --task push --hold-head --init glide_legs_v1 --steps 5000000 --run push_legs_v1
$PY scripts/play.py --task push --run push_legs_v1 --tries 20 --video ~/robotics/rl-lab/videos/duck_push_legs_policy.mp4

$PY ~/robotics/rl-lab/scripts/publish_videos.py
echo "done $(date -u)"
