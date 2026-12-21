# G1 EDU: person following + obstacle avoidance

Person following and obstacle avoidance for the **Unitree G1 EDU** humanoid, run on the robot's own
user computer (Jetson, `192.168.123.164`). We wrote and tested it on a real G1. It's shared here in case it helps
someone else get following working on theirs.

It's research code, taken out of a bigger project, so expect rough edges. **Keep the remote in your hand:** its
damping / e-stop is the real stop.

## What it does

- **Follows one person.** Stand 0.8–3 m in front of the robot at start and you get locked as the target. The robot
  keeps you locked using the head D435 (YOLO pose), an optional top-of-head camera, and OSNet re-ID. When re-ID isn't
  sure, it falls back on where you should be.
- **Avoids obstacles.** It combines Livox Mid-360 lidar points with D435 depth (the lidar is nearly blind straight ahead
  below ~1 m) and plans a free corridor toward the person. It slows down near obstacles and gives way to things that
  move.
- **Stops safely.** There's a hard front-box stop, stale-sensor stops (lidar, camera or odometry older than 0.3 s), a
  dead-man key in `--live` (hold space), and a 0.3 m/s speed cap in testing. Every command is
  `LocoClient.SetVelocity(..., duration=0.4)`, so the robot stops on its own if the script dies.
- **Can be tuned offline.** There's a MuJoCo room simulator, replay of recorded sessions through the planner, and a
  parameter search that runs on all CPU cores.

Results from our robot are in [FOLLOW_STATUS_2026-12-02.md](FOLLOW_STATUS_2026-12-02.md). For example, on replayed
sessions the robot stayed on the right person **88.5 %** of the time (it was 80.6 %), and it kept walking when it
should **77.1 %** of the time (it was 70.0 %).

## Layout

| Path | What |
|---|---|
| `cashier/follow.py` | The decision part: target tracking, corridor planner, speed control (no robot I/O) |
| `tools/follow_real.py` | The full loop on the real robot (sensors → `follow.py` → `LocoClient`) |
| `tools/follow_real_stable.py` | An older, smaller version of the real-robot loop: easier to read first |
| `cashier/mid360.py`, `tools/livox_host.py` | Mid-360 point reader; changes which host the lidar sends to |
| `cashier/person_cam.py`, `topcam.py`, `top_people.py`, `fusion.py` | Cameras, people detection, lidar + camera fusion |
| `cashier/reid.py`, `osnet*.py`, `appearance.py` | Re-identification (OSNet: MIT, © Kaiyang Zhou) |
| `cashier/comoving.py`, `point_go.py`, `arms.py` | Moving-point filter, go-to-goal, masking out the robot's own arms |
| `cashier/arm_copy.py`, `arm_gestures.py`, `hands.py` | Optional: copying the followed person's arm movements |
| `sim/follow_sim.py`, `sim/follow_params*.json` | MuJoCo simulator + the tuned parameters |
| `tools/replay_avoid.py`, `tools/tune_avoid.py`, `tools/follow_bench.sh` | Replay, tuning, benchmark |
| `tools/fullbody/clearance.py` | Lidar clearance around the robot, shared with other motion programs |
| `config/*.json` | Our camera mount calibration and re-ID thresholds. **Re-fit these for your robot.** |
| `FOLLOW_STATUS_*.md` | Notes on our work: what we changed, measured numbers, what didn't work |

## Hardware we used

- G1 EDU, Jetson user computer at `192.168.123.164` (Unitree's default address)
- Head Intel RealSense D435, plus a second RealSense on top of the head (optional, `--top-follow`)
- Livox Mid-360 (by default it sends to `.161`; we pointed it at `.164` with `tools/livox_host.py`)

## Setup

On the robot (Python 3.8 is fine):

- [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) + cyclonedds
- `numpy`, `scipy`, `opencv-python`, `pyrealsense2`, `ultralytics` (YOLO pose), `torch` (for re-ID)
- A YOLO pose model, passed with `--model` (we used `yolo11n-pose.pt`)
- OSNet weights in `models/reid/` (`osnet_x1_0_msmt17.pth`), from <https://huggingface.co/kaiyangzhou/osnet>

For the simulator on a PC: `mujoco`, `numpy`, `opencv-python`, plus the G1 model from
[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), cloned to `sim/third_party/unitree_mujoco`.

**Things to change for your robot:**
- `--head-cam` defaults to our head camera's serial number. Pass yours.
- Re-fit the camera mount numbers in `config/top_camera.json` for your setup.

## Run

Copy the repo to the robot (`bash tools/robot_follow.sh --copy-only`), or run it there directly:

```bash
python3 tools/follow_real.py --check                 # sensors only, never moves
python3 tools/follow_real.py                         # dry run: prints the commands it WOULD send
python3 tools/follow_real.py --live                  # moves only while you hold SPACE; 0.3 m/s cap
python3 tools/follow_real.py --live --goal 3,0       # avoidance test: walk to a point, no person
```

To use the simulator and tuning on a PC:

```bash
python sim/follow_sim.py --seeds 0-9
python sim/follow_sim.py --seeds 3 --video out/videos/follow.mp4
python tools/tune_avoid.py --check sim/follow_params.json
```

`tools/replay_avoid.py` and `tools/follow_bench.sh` need recordings made with `follow_real.py`'s recorder.
**Our recordings aren't included** because they show people. Record your own.

## Not included

These parts of the original project were left out on purpose:

- **Face recognition** (`--faces`) and anything that remembers people
- **Voice clips.** The status messages fall back to silence, but the phrase texts are in `voice/`.
- **Recordings and datasets**, and the person-check CNN weights (`config/person_check.npz`). Without the weights,
  `person_check` just turns itself off.
- Other projects that `follow_real.py` mentions (a voice assistant, gym counting, a web remote). Their options print
  "not available" or do nothing.

## License

MIT. See [LICENSE](LICENSE). `cashier/osnet.py` and `osnet_ain.py` are from
[deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid) (MIT, © 2018 Kaiyang Zhou).
