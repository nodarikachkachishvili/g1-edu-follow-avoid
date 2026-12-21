#!/usr/bin/env bash
# One command to check a following / avoidance change against everything recorded (run on the training PC).
#   bash tools/follow_bench.sh            # replays only (~10 min, all cores)
#   bash tools/follow_bench.sh --sim      # + 240 held-out MuJoCo rooms (collisions; ~45 min)
#   walker contacts need >= 480 rooms to judge: TUNE_HELD=960 python tools/tune_avoid.py --check <params.json>
# Needs the detection caches out/fusion/dets_1125.pkl / dets_1126.pkl (tools/fusion_cache.py <sessions>, then copy
# out/fusion/dets.pkl) and re-ID vectors (made on first use). Add new days to DAYS below.
# Compare the printed lines with the last run in out/follow_bench.log before committing.
# Numbers to beat (2026-11-27): 1125 right 96.6 % wrong 0.2 % | 1126 right 78.4 % wrong 1.8 % | walking 65.1 % (sim 720 rooms: obstacle 4, walker 201)
set -e
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/g1_vision_env/bin/python}
SIM_PY=${SIM_PY:-$HOME/g1_sim_env/bin/python}
LOG=out/follow_bench.log
TMP=$(mktemp -d)
# day : detection cache : top camera mount at that time (yaw,x,y; empty = config/top_camera.json)
# (1126 pinned: config/top_camera.json moved to yaw 0.148 for the 2026-12-01 mount)
DAYS=("1125:out/fusion/dets_1125.pkl:-0.0869,0.118,0.015" "1126:out/fusion/dets_1126.pkl:0.0783444454814922,-0.009437498255738822,-0.006369967871875416"
      "1201:out/fusion/dets_1201.pkl:0.09442231253289324,0.067,0.04")
for d in "${DAYS[@]}"; do
  IFS=: read -r name dets mount <<< "$d"
  M=(); [ -n "$mount" ] && M=(--mount="$mount")
  ( $PY tools/replay_target.py --dets "$dets" "${M[@]}" --reid osnet_x1_0 \
      --variant top_metric=\"emb\" top_thr=0.55 top_loose=0.55 top_relock_thr=0.45 top_margin=0.08 top_anywhere=True top_cont=0.65 top_cont_alone=2.0 2>/dev/null \
      | grep "all" | tail -1 | sed "s/^ *all *: /tracking $name (robot settings, re-ID): /" > "$TMP/t_$name" ) &
done
( $PY tools/replay_avoid.py recordings/20261126_1[56]* recordings/20261126_2[12]* 2>/dev/null | grep "walking" \
    | sed "s/^current robot code */avoidance replay 2026-11-26: /" > "$TMP/a" ) &
( $PY tools/replay_avoid.py recordings/20261201_* 2>/dev/null | grep "walking" \
    | sed "s/^current robot code */avoidance replay 2026-12-01: /" > "$TMP/a2" ) &
wait
{ echo "=== $(date '+%F %T') $(git rev-parse --short HEAD)$(git diff --quiet || echo ' +uncommitted')"; cat "$TMP"/t_* "$TMP/a" "$TMP/a2"; } | tee -a "$LOG"
if [ "$1" = "--sim" ]; then
  echo '{}' > "$TMP/none.json"
  $SIM_PY tools/tune_avoid.py --check "$TMP/none.json" 2>/dev/null | grep "^current" | sed 's/^current */sim 240 rooms: /' | tee -a "$LOG"
fi
rm -r "$TMP"
