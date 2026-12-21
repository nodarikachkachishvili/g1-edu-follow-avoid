# Following / avoidance - status 2026-11-27 (night work on the PC; NOTHING of this has run on the robot yet)

Data: the 14 robot sessions of 2026-11-26 (follow-data branch) + the 2026-11-25 two-person sessions.
Everything below is measured by replaying the recordings through the robot's own code and in the MuJoCo rooms.
One command repeats all of it: `bash tools/follow_bench.sh [--sim]` (log in out/follow_bench.log).

## What the 2026-11-26 runs showed
* The person was tracked only 44.5 % of the time; in 52 of 71 losses a camera still saw them.
* Walking only 37.5 % of the time it should; the path to the person was clear in 83 % of the "obstacle" stops.
* Calibration is fine: head vs top camera agree to 1-3 deg, lidar floor within 3 cm / 3 deg.

## Changes in tools/follow_real.py (robot code), with replay / sim numbers
| Change | Effect |
|---|---|
| Shirt veto 0.55 -> 0.70 (colour mode) | 2026-11-26 on the person 44.5 -> 57.3 %; 2026-11-25 wrong person 0 -> 0.1 % |
| Obstacle memory 1.5 -> 0.8 s | walking when it should 37.5 -> 45 %; 240 sim rooms: no extra contact |
| Reflection check: reject a far person only if something solid is in front | 1.8-3 m: 23 -> 57 % |
| **Learned re-ID (OSNet x1.0, MSMT17) for the top camera** (`--top-reid`, default with --top-follow) | 2026-11-26 68.2 -> 73.6 %, wrong 2.9 -> 1.2 %; 2026-11-25 93.0 -> 95.6 % |
| Clear re-ID match anywhere when the person is not where expected (top_anywhere) | 2026-11-26 73.6 -> 78.4 %; 2026-11-25 95.6 -> 96.6 %, wrong 0.2 % |
| Recordings keep 20,000 lidar points per cycle (was 6,000) | replays see what the robot saw |

**Total (replay, robot settings with --top-follow): 2026-11-26 44.5 -> 78.4 % on the person (wrong 1.8 %),
2026-11-25 92.3 -> 96.6 % (wrong 0.2 %).**

**Walking when it should (afternoon, 5-h search + checks): 45.8 -> 65.1 %** (replay 2026-11-26; all recordings 67.0 ->
78.1 %). Cause: 297 of 399 "slow" cycles were the slow speed-up after a stop; most yields were noisy "moving" points.
Robot default now: speed-up 0.6 -> 1.4 m/s^2, yield only after 3 cycles of movement, ignore movers within 1.4 m of
the followed person. MuJoCo, 720 rooms never used for tuning: obstacle rooms 5 -> 4, walker rooms 212 -> 201, reached
the person 78.5 -> 78.4 %. The hard front stop is unchanged. The search's own best walked more only with more walker
contacts (not used). keepup / careful now sit on top of these.

Opt-in avoidance profiles (`--avoid-profile`, default unchanged), 240 held-out sim rooms vs the default:
* `keepup`: reached the person 79.6 -> 91.7 %, lost 24.9 -> 19.7 %, 0 obstacle rooms, but walker contacts 72 -> 76
* `careful`: walker contacts 72 -> 68, clearance 6.5 -> 16.4 cm, but reached the person only 67.9 %

## Tried and NOT used (replay said no)
Re-ID fine-tuned on our recordings (too few negatives; held-out worse), OSNet-AIN (no better), view gallery (drifted
to the other person, wrong 19 %), no veto on the tracked person (wrong 17.8 %), take back a lone person at once,
head-camera id switch accepted by top camera, continuity rule < 1 s, top-confirmed rejected head detections, world-
frame head ids, removing the reflection check entirely (same gain as the new rule, but follows reflections).

## How to run the new code on the robot
`git pull && bash tools/robot_follow.sh --copy-only` from the laptop (copies the re-ID code + 26 MB of weights), then on
the robot `echo tools/follow_real.py > ~/g1-cashier/out/follow.program` (the daemon otherwise runs
follow_real_stable.py) and start with `--top-follow`. The log must say `look = osnet_x1_0 re-ID (cuda)`; without CUDA
it falls back to shirt colours; `--top-reid osnet_x0_25` is 4x lighter if the Jetson is too busy.
Test: TEST_ROUTINE.md (same 9 steps every time).

## Still weak / next
* Close range (< 1.8 m) on 2026-11-26: ~80 %. The head camera loses / renumbers people up close; one tracker for
  both cameras + lidar would fix more (a bigger change - needs robot tests).
* 2026-11-26 was much harder than 2026-11-25 (several people, light clothes, 1 m/s, motion blur).
* Biggest step still: a UWB tag on the person (exact position + identity) - and it would label every test.
