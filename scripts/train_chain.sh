#!/bin/bash
# Train the basic skills in order, each starting from the one before, and score each one:
#   stand_v2 (already running)  ->  glide_v1  ->  push_v1
# Runs outside any chat session. Every Python process exits when its part is done, so memory is freed at the end.
#
#   setsid nohup scripts/train_chain.sh > runs/chain.out 2>&1 < /dev/null &
#   tail -f runs/chain.out
set -e
cd "$(dirname "$0")/.."
PY=~/robotics/rl-lab/.venv/bin/python
export OMP_NUM_THREADS=1

echo "waiting for stand_v2 to finish $(date -u)"
while pgrep -f "train_and_score.sh stand_v2" > /dev/null; do sleep 30; done
test -f runs/stand_v2/model.zip

echo "glide_v1 start $(date -u)"
$PY scripts/train.py --task glide --init stand_v2 --steps 1500000 --run glide_v1
$PY scripts/play.py --task glide --run glide_v1 --tries 20

echo "push_v1 start $(date -u)"
$PY scripts/train.py --task push --init glide_v1 --steps 5000000 --run push_v1
$PY scripts/play.py --task push --run push_v1 --tries 20

$PY ~/robotics/rl-lab/scripts/publish_videos.py
echo "done $(date -u)"
