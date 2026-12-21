#!/usr/bin/env bash
# Copy this repo to the G1 user computer and run tools/follow_real.py there.
#   bash tools/robot_follow.sh --check      # sensors only
#   bash tools/robot_follow.sh              # dry run
#   bash tools/robot_follow.sh --live       # moves while space is held
#   bash tools/robot_follow.sh --copy-only  # only copy
# Needs ssh key login to the robot (ssh-copy-id) and nothing else holding the D435.
# PY = Python on the robot with torch, ultralytics, pyrealsense2 and unitree_sdk2_python importable.
set -e
ROBOT=${ROBOT:-unitree@192.168.123.164}
PY=${PY:-python3}
cd "$(dirname "$0")/.."
tar cf - --exclude=out --exclude=recordings --exclude=sim/third_party --exclude=.git . \
  | ssh -o LogLevel=ERROR "$ROBOT" "mkdir -p ~/g1-edu-follow-avoid && tar xf - -C ~/g1-edu-follow-avoid"
if [ "$1" = "--copy-only" ]; then echo "copied to $ROBOT:~/g1-edu-follow-avoid"; exit 0; fi
exec ssh -t -o LogLevel=ERROR "$ROBOT" "cd ~/g1-edu-follow-avoid && exec $PY tools/follow_real.py $*"
