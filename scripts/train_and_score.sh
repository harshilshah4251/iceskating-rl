#!/bin/bash
# Train one run, then score it on 20 tries and save a video. Runs on its own, outside any terminal session:
#
#   setsid nohup scripts/train_and_score.sh push my_run --init stand_v2 --steps 5000000 < /dev/null > /dev/null 2>&1 &
#
# Arguments: TASK RUN, then any train.py options. Output goes to runs/RUN.out (watch it with tail -f).
# Optional settings, from the environment or an untracked .env.local file in the repo root:
#   PYTHON       python to use (default: python on PATH)
#   VIDEO_DIR    where videos go (default: videos/)
#   AFTER_SCORE  command to run when scoring is done, e.g. to upload the video
set -e
TASK=$1
RUN=$2
shift 2
cd "$(dirname "$0")/.."
[ -f .env.local ] && source .env.local
PY=${PYTHON:-python}
VIDEO_DIR=${VIDEO_DIR:-videos}
export OMP_NUM_THREADS=1  # one thread per duck process; the ducks already run in parallel
mkdir -p runs "$VIDEO_DIR"
exec > "runs/$RUN.out" 2>&1
echo "$RUN start $(date)"
$PY scripts/train.py --task "$TASK" --run "$RUN" "$@"
$PY scripts/play.py --task "$TASK" --run "$RUN" --tries 20 --video "$VIDEO_DIR/duck_$RUN.mp4"
if [ -n "$AFTER_SCORE" ]; then $AFTER_SCORE; fi
echo "done $(date)"
