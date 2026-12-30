#!/bin/bash
# Train push with the real-stroke rewards, from a chosen starting policy, then score it.
#   setsid nohup scripts/train_stroke.sh push_stroke_a push_legs_v2 > /dev/null 2>&1 < /dev/null &
#   setsid nohup scripts/train_stroke.sh push_stroke_b stand_legs_v1 > /dev/null 2>&1 < /dev/null &
#   tail -f runs/push_stroke_a.out
set -e
RUN=$1
INIT=$2
cd "$(dirname "$0")/.."
PY=~/robotics/rl-lab/.venv/bin/python
export OMP_NUM_THREADS=1
exec > "runs/$RUN.out" 2>&1
echo "$RUN start from $INIT $(date -u)"
$PY scripts/train.py --task push --hold-head --own-heading --stroke --init "$INIT" --envs 24 --steps 5000000 --run "$RUN"
$PY scripts/play.py --task push --run "$RUN" --tries 20 --video ~/robotics/rl-lab/videos/duck_$RUN.mp4
$PY ~/robotics/rl-lab/scripts/publish_videos.py
echo "done $(date -u)"
