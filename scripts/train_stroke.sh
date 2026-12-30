#!/bin/bash
# Stroke push run: 10 leg motors, heading-based rewards, real-stroke rewards, 12 ducks, 5 M decisions.
#
#   setsid nohup scripts/train_stroke.sh push_stroke stand_legs_v1 < /dev/null > /dev/null 2>&1 &
#   setsid nohup scripts/train_stroke.sh push_stroke_mirror push_stroke --mirror < /dev/null > /dev/null 2>&1 &
#
# Arguments: RUN INIT, then any further train.py options.
RUN=$1
INIT=$2
shift 2
exec "$(dirname "$0")/train_and_score.sh" push "$RUN" --hold-head --own-heading --stroke --init "$INIT" \
    --envs 12 --steps 5000000 "$@"
