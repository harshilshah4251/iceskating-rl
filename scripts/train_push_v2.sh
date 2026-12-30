#!/bin/bash
# Rerun push_legs_v2 alone (the v2 chain stopped 7 s after push started, before its first round).
#   setsid nohup scripts/train_push_v2.sh > /dev/null 2>&1 < /dev/null &
#   tail -f runs/push_legs_v2.out
set -e
cd "$(dirname "$0")/.."
PY=~/robotics/rl-lab/.venv/bin/python
export OMP_NUM_THREADS=1
exec > runs/push_legs_v2.out 2>&1
echo "push_legs_v2 start $(date -u)"
rm -rf runs/push_legs_v2
$PY scripts/train.py --task push --hold-head --own-heading --init glide_legs_v2 --envs 32 --steps 5000000 --run push_legs_v2
$PY scripts/play.py --task push --run push_legs_v2 --tries 20 --video ~/robotics/rl-lab/videos/duck_push_legs_v2.mp4
$PY ~/robotics/rl-lab/scripts/publish_videos.py
echo "done $(date -u)"
