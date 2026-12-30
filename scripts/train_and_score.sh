#!/bin/bash
# Train the stand task, then score it and make the video. Runs on its own, outside any chat session.
# Every Python process ends when its part is done, so all memory is freed when this script ends.
#
#   setsid nohup scripts/train_and_score.sh stand_v1 1500000 12 > runs/stand_v1.out 2>&1 &
#
# Watch it with:  tail -f runs/stand_v1.out
set -e
RUN=${1:-stand_v1}
STEPS=${2:-1500000}
ENVS=${3:-12}
cd "$(dirname "$0")/.."
PY=~/robotics/rl-lab/.venv/bin/python
export OMP_NUM_THREADS=1
echo "start $(date -u)"
$PY scripts/train_stand.py --envs "$ENVS" --steps "$STEPS" --run "$RUN"
echo "trained $(date -u)"
$PY scripts/play_stand.py --run "$RUN" --tries 20
$PY ~/robotics/rl-lab/scripts/publish_videos.py
echo "done $(date -u)"
