# Following / avoidance / arm copying - status 2026-12-02 (night work on the PC; NOTHING of this has run on the robot yet)

Data: follow-data parts 1-21 - the 2026-11-25 / 11-26 sessions, the 17 follow sessions of 2026-12-01 (office, many
people, crowds of children, mostly dark clothes) and the 6 arm-copy sessions of 2026-12-01 (3 with wrists, part 21).
`20261201_215203` ends with files cut off while saving (empty lidar / images, a zeroed last line): the readers skip
them now. Everything is measured by replaying the recordings through the robot's own code (and MuJoCo rooms for
avoidance). `bash tools/follow_bench.sh [--sim]` repeats the follow numbers (log: out/follow_bench.log).

## Baseline -> now (replay, robot settings: F1+A, --top-follow, re-ID osnet_x1_0, PLAN_Z_MIN 0.12)

| Day | On the right person | Wrong person | Nobody | Lost while alone in the head camera |
|---|---|---|---|---|
| 2026-11-25 | 96.6 -> **97.2 %** | 0.2 -> 0.2 % | 3.2 -> 2.6 % | 1.5 -> 0.7 % |
| 2026-11-26 | 78.4 -> **80.7 %** | 1.8 -> 1.8 % | 19.8 -> 17.6 % | 6.7 -> 5.8 % |
| 2026-12-01 | 80.6 -> **88.5 %** | 3.3 -> 3.3 % | 16.1 -> 8.2 % | 8.9 -> 2.8 % |

(2026-12-01 "right / wrong" uses the 2-way shirt-brightness labels, which mix people up on this day - see re-ID below.
The number to trust there is that wrong did not rise while nobody halved.)

Arm copying (6 sessions, 573 s of copying): total delay person -> robot arm **0.52 -> 0.41 s**, wobble when still
0.74 -> 0.73 deg, the arm follows a single wrong reading 5.7 -> 4.9 deg.

Avoidance: walking when it should **68.2 -> 73.3 %** (11-26) / **70.0 -> 77.1 %** (12-01) - see 4 (day 2 of the work).

## What changed (code on real-robot-follow)

1. **Follow - top camera keeps the person by position when re-ID is unsure** (`top_cont=0.65, top_cont_alone=2.0`
   in follow_real.py's Target for --top-follow; commit 1f097ffd). Why: in ~60 % of the "nobody" frames the top camera
   saw the followed person exactly where expected (12-01: median 0.27 m from the prediction) but OSNet said 0.60 >
   0.55 - in dark clothes strangers score ~0.57, so looks cannot decide, position can. Rule: head camera lost them,
   < 1 s since the last sighting, exactly one top-camera person within 0.5 m of where they should be and nobody else
   within 2.0 m, re-ID <= 0.65. Numbers in the table above.
   Not adopted: nobody-else radius 1.2 m (11-25 wrong 0.2 -> 1.3 %), re-ID 0.70 / 0.75 (11-26 wrong 1.8 -> 2.1-2.3 %),
   0.5 s window (no gain), re-ID 0.60 (less gain, 84.2 % on 12-01).
2. **Top camera mount refit** (config/top_camera.json): 3009 frames with one person in both cameras on 12-01; yaw
   +8.5 -> +5.4 deg, x -0.01 -> +0.07 m, y -0.01 -> +0.04 m; head-vs-top residual 11.8 -> 10.8 cm; fitted on half the
   sessions, the other half 12.9 -> 10.2 cm; the sessions agree (+4.8..+7.3 deg). Tracking unchanged by it (80.2 ->
   80.5 %). Valid as long as the camera stays where it was on 12-01.
3. **Arm copying** (cashier/arm_copy.py, commit b4ef081a): median-of-3 replaced by a **jump gate** (a solve > 0.4 rad
   from the filtered goal passes only when the next solve confirms it - one wrong reading still never moves the arm,
   but normal moves are no longer one measurement late) and One-Euro beta 2.3 -> **1.0** per rad/s. Grid of 288
   settings (tools/eval_arm_copy.py --tune; the arm fitted per joint as delay 0.04-0.16 s + lag 0.08-0.22 s):
   less delay in **all 6 sessions** (0.48-0.81 -> 0.39-0.49 s). RATE 2.2 and KP 50 stay: 3.0 rad/s or KP 60 gave
   0.01-0.03 s for 5-10 % more wobble. Baseline per joint: error median 2-4 deg, elbow p90 26-29 deg, ~5.5 new arm
   solutions per second (the top camera's pose rate is now the largest part of the delay).
   hits_body guard: not measurable from the recordings (the guarded solve is not logged) - log it next run.

4. **Avoidance - corridor stops** (cashier/follow.py option `mem_skip_tall`, default off; robot_config sets 0.5).
   Breakdown of the corridor stops (the biggest hold, 11-12 %): 97 % while "avoiding" at a big heading (median
   40-55 deg) with the chosen path free; the straight-ahead stop strip blocked by REMEMBERED points (85 %, live only
   7-21 %) 0.2-0.4 m ahead - a few stray chest-height lidar returns per scan (z 0.9-1.1 m; the head camera shows
   empty floor there, checked on 28 frames) that the 0.8 s memory stacks past min_pts 3. Not the robot's hands (2 %
   within 0.25 m). Fix: in the head camera's cone, remembered points that were higher than 0.5 m when seen are
   dropped from 0.15 m (before: 0.35 m); low ones (boxes at the feet, the blind zone the memory is for) stay.
   Replay: corridor-stop 11.0 -> 7.7 % (11-26), 12.1 -> 7.0 % (12-01). MuJoCo, 960 held-out rooms 1000-1959:
   obstacle rooms 8 -> 8, walker rooms 284 -> 284, walk 76.3 -> 81.0 %, reached the person 79.2 -> 78.9 %, lost
   25.1 -> 25.1 %. Not adopted: all remembered points from 0.15 m (same replay gain, obstacle rooms 8 -> 9 and
   walker 284 -> 285), from 0.20 m with a 50 deg cone (obstacle rooms 5 -> 8 of 480), stop memory 0.2 m (6 vs 5).
   `TUNE_HELD` / `TUNE_HELD_START` in tune_avoid.py pick the held-out rooms (walker counts need >= 480).

## 2026-12-01 wrong person 3.3 % - checked by eye (not fixed)
321 wrong frames in 30 episodes, 3 sessions (185905, 202210, 184837: crowds of children right at the robot). Source:
head camera 226, top camera "gap" rule 90, other top rules 5 (`Target.how` now says which rule found them). Most
episodes keep the SAME track id from before they turned "wrong" - the 2-way shirt-brightness label flipped on one
person (sheets: the tracked one is the child standing at the robot, often the same shirt as the "followed" crop). Real
switches: a few head-camera id changes between children side by side < 1.2 m (38 -> 27, 4 -> 8, 3 -> 10). A re-lock
rule "only if one person near" changed nothing (they do not go through the re-lock), so nothing adopted; this needs
a person-labelled 12-01 to measure, not the brightness labels.

## Tried and NOT adopted

* **Re-ID fine-tuning on the GPU** (tools/train_reid.py on our own tracks: same track = same person, two people in one
  image = different; bf16 so it fits the 8 GB card). `cand_g1_1201` (12-01 minus 3 held-out sessions, 4000 steps):
  re-find equal-error on days it never saw 11-26 35.9 -> 31.4 %, 11-25 7.0 -> 6.7 %; replay 11-25 wrong 0.2 -> 0.1 %,
  12-01 held-out wrong 10.7 -> 9.4 %, but **11-26 wrong 1.8 -> 2.9 %** (right 80.7 -> 83.7 %); no threshold setting
  fixed that (6 tried). `cand_g1_b` (12-01 + 11-25, stronger teacher): 11-26 wrong 2.5 %. Rule "no day worse" -> the
  robot keeps osnet_x1_0. Other stock models (osnet_x0_25, osnet_ain_x1_0) are not better on 12-01's top camera
  (same-walk EER 23.3 / 25.7 / 23.7 %). Weights in models/reid/cand_g1_1201.pth / cand_g1_b.pth (not in git).
* **Ground truth for 12-01 by person clustering** (tools/label_people.py): sheets checked by eye - crowds of children
  right at the camera and several men in black; clusters are not pure, so not used for scoring.
* **Avoidance search** (tune_avoid.py, TUNE_SPACE=walk, 10 x 12 candidates, replay incl. 12-01 + 120 sim rooms, 1.7 h):
  the best did not walk more. On the 240 held-out rooms: walk 76.3 -> 76.3 %, box/pillar contact rooms **3 -> 0**,
  walker contact rooms **77 -> 58**, clearance p10 6 -> 12 cm, but reached the person 77.5 -> 73.8 % and lost them
  24.8 -> 27.7 %. Safer, not better at following - left as an option (out/tune_avoid_1201_best.json: slow_dist 1.00,
  front_cone 38, margin 0.22, yield_dist 1.64, w_turn 0.19, stop_mem_r 0.82, ...), not the default.
* **Hands** (tools/eval_hands.py, MediaPipe 0.10.9 on Python 3.8 - same as ~/hands_venv): 932 wrists, robot now finds
  39.7 % (hanging hands 31.8 %, others 49.4 %). conf 0.15, full model, crop x1.6 / x3.0, forearm-upright rotated
  crops, CLAHE, MediaPipe Holistic on the person: 36-42 %, none worth it. At 1.5-2.5 m a hand is 25-35 px - too small;
  a closer / higher-resolution view (1280x720 on the top camera) is the next thing to try, not settings.

* **Re-ID fine-tuning, attempt 3** (all three days, held-out sessions from each: 11-25 231334, 11-26 223205 /
  223308 / 161249, 12-01 185905 / 202210 / 185522; 4000 steps): on the held-out sessions EXACTLY the same tracking as
  osnet_x1_0 (11-25 right 98.6 / wrong 0.0 %, 11-26 69.9 / 4.9 %, 12-01 78.3 / 6.5 %; vectors cos 0.97 to the
  original) - no gain, the robot keeps osnet_x1_0 (models/reid/cand_g1_all.pth, not in git).
* **Avoidance search 2** (after mem_skip_tall; TUNE_SPACE=walk, 12 x 12, 1.75 h, out/tune_avoid_1202.json): best =
  safer, not better: walk 81.0 -> 78.6 %, reached the person 83 -> 78 %, lost 24 -> 26 %, walker rooms 37 -> 30 of
  120 search rooms. Not adopted.

## Deploy (exact settings)

* `git pull` on real-robot-follow; run as before with `--top-follow` (re-ID osnet_x1_0 stays). The new Target
  settings and the arm-copy filter are code defaults - nothing to pass.
* config/top_camera.json: yaw 0.0944, x 0.067, y 0.040 (only if the top camera has not moved since 12-01).
* First robot check: follow in the office with several people; watch "found again by the top camera" and whether it
  ever stays on someone else; arm copy: the arm should lag visibly less, with no jumps on bad frames.

## New (offline only)
* `cashier/hand_raise.py` + `tools/eval_gestures.py`: hand-raise "follow me" detector. 0.71 h of follow recordings:
  1 trigger, and that person really held a hand up. Not wired into follow_real.py yet (docs/IDEAS_NEXT.md #1).
* `--point-go` (docs/IDEAS_NEXT.md #2): point at the floor with a straight arm for 1.5 s -> the robot walks there (goal
  mode), turns back, idle. cashier/point_go.py + tools/eval_point_go.py: 0 false triggers in 0.89 h of recordings
  (synthetic geometry exact); floor 1.21 m below the top camera (depth histogram, 12-01 mount) - ankles are not usable
  for it (cut off at the image edge). Pointing error not measured yet: needs staged tape-mark recordings.
