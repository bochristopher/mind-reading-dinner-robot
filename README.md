# Mind-Reading Dinner Robot

Type a natural-language hint ("the spicy one"), and the **Seeed reBot-DevArm
B601-DM** picks the right object off the dinner table. Built on
[Reflex (`rfx`)](https://docs.tryreflex.ai) as the runtime, with a custom
hardware adapter for the reBot's Damiao CAN motors and Orbbec Gemini 2 RGB-D
camera.

## Two paths to the same demo

This repo carries two end-to-end implementations of the same product, sharing
the same hardware/skills/config layer:

1. **Agent path (ships today, no training data needed).** An LLM agent
   (`rfx.Agent` + Claude/GPT) routes the user's hint to small Python skills
   like `look_at_table`, `find_object(hint)`, `pick_at_last_target`. Grounding
   is done by an off-the-shelf VLM (Molmo, optional). This is what `app.py`
   runs.
2. **Learned-policy path (week-2, after you collect demos).** Teleoperate the
   reBot to record demos, train a VLA on the dataset, deploy via `rfx.deploy`.
   The training dataset is a **reBot-native format** (JSON Lines + `.npy`
   frames — no LeRobot, no third-party dataset framework), see
   `teleop/recorder.py`. The deployment surface is `policies/vla_policy.py`.

The `hardware/`, `configs/`, `lib/` layers are the same in both paths.

## Architecture

```
                       configs/rebot_b601_dm.yaml
                       (rfx RobotConfig: 7 DOF, joint limits, cameras)
                                  |
                                  v
hardware/__init__.py  -->  rfx.register_driver("rebot_b601_dm", RebotBackend)
                                  |
                                  v
hardware/rebot_driver.py
   +- MotorbridgeBackend  (real CAN, Damiao motors)         <- requires hw
   +- MockBackend         (in-memory simulator)             <- ships with tests
                                  |
                                  v
                        rfx.RealRobot(config)
                                  |
              +---------------+---+----+---------------+
              |               |        |               |
              v               v        v               v
       skills/dinner_skills   teleop/record_demos      policies/vla_policy
       (@rfx.skill atoms)    (mock-runnable today,    (placeholder until
              |               real once leader plugs)  trained checkpoint
              v                                        exists)
       rfx.Agent(model="claude-...", skills=...)
              |
              v
       agent.execute("the spicy one")
```

## Platform

`rfx-sdk` requires CPython 3.13. PyTorch ships wheels for **Apple Silicon
macOS, Linux x86_64, and Linux ARM64** — but **not Intel macOS**. If you're on
an Intel Mac the repo will clone fine but the runtime layer won't install;
develop on an Apple-Silicon Mac, a Linux box, or the NVIDIA Jetson.

## Setup

```bash
git clone https://github.com/bochristopher/mind-reading-dinner-robot.git
cd mind-reading-dinner-robot

# Python 3.13 via uv (or use any 3.13 you already have).
uv venv --python 3.13 venv
source venv/bin/activate
uv pip install -r requirements.txt

# Optional: env vars for the agent + grounding.
cp .env.example .env
# Fill in: ANTHROPIC_API_KEY, MOLMO_ENDPOINT_URL/MOLMO_API_KEY (optional).
```

Hardware-only deps (skip these for mock runs):

```bash
# pyorbbecsdk — Orbbec Gemini 2 driver (build from source per Orbbec's docs)
git clone https://github.com/orbbec/pyorbbecsdk.git && cd pyorbbecsdk
pip install -r requirements.txt && mkdir build && cd build
cmake -Dpybind11_DIR=$(pybind11-config --cmakedir) .. && make -j4 && make install

# Motorbridge — Seeed's Damiao CAN motor SDK (per https://motorbridge.seeedstudio.com)

# reBot URDF (for Pinocchio FK/IK on the agent path)
git clone https://github.com/vectorBH6/reBotArm_control_py.git ~/code/reBotArm_control_py
export REBOT_URDF=~/code/reBotArm_control_py/urdf/reBot-DevArm_fixend_description/urdf/reBot-DevArm_fixend.urdf
```

## Smoke tests

Hardware-free, run any time:

```bash
# Driver round-trip in mock mode (registers, observes, acts, clips limits)
python tests/test_rebot_driver.py

# Pixel/depth -> camera -> base, pick-zone safety
python tests/test_geometry.py

# Pinocchio FK/IK on the reBot URDF (needs $REBOT_URDF)
python tests/test_pinocchio.py
```

Hardware-required:

```bash
# Orbbec live RGB+depth, click to print depth + 3D point in camera frame
python tests/test_camera.py

# Arm: home -> small square -> home (Motorbridge)
python tests/test_arm.py
```

## Run the demo (agent path)

```bash
# Mock mode - no arm/camera needed
python app.py --mock "the spicy one"
python app.py --mock --interactive

# Real hardware
python app.py "the spicy one"
```

What happens under the hood:

1. `app.py` loads `configs/rebot_b601_dm.yaml`, builds `rfx.RealRobot(...)` —
   resolves to `RebotBackend` via the rfx driver registry.
2. `skills.build_skills(robot)` returns `@rfx.skill` atoms bound to that robot.
3. `rfx.Agent(model="claude-sonnet-4", skills=...)` wires the LLM to the skills.
4. `agent.execute("the spicy one")` makes the LLM call `look_at_table()` ->
   `find_object("the spicy one")` -> `pick_at_last_target()`.

## Run the demo (learned-policy path)

```bash
# Step 1: collect demos via teleop (mock first to validate the loop)
python -m teleop.record_demos --mock --episodes 3 --duration 5
# Real teleop: hook your leader-arm reader into teleop/record_demos.py
python -m teleop.record_demos --episodes 50 --duration 20

# Step 2: train your VLA on datasets/dinner-demos/ (your training stack of
#         choice; the format is JSON Lines + .npy frames per episode).

# Step 3: deploy
rfx deploy runs/dinner-vla-v1 --robot rebot_b601_dm
# or from Python:
python -m policies.vla_policy runs/dinner-vla-v1
```

## Calibration

The eye-to-hand transform between the camera and the arm base is computed once
per physical setup:

```bash
# Print a ChArUco board, attach to the gripper, run:
python calibration/calibrate_handeye.py
# -> calibration/T_base_cam.npy (gitignored, machine-specific)
```

`lib/geometry.py` reads that file at load time. If it's missing, skills that
need the base-frame transform fall back to camera-frame coordinates and refuse
to drive the arm.

## Hardware

| Component                | Driver                 | Role                              |
| ------------------------ | ---------------------- | --------------------------------- |
| Seeed reBot B601-DM      | Motorbridge over CAN   | 6-DOF + gripper follower arm      |
| Star Arm 102-LD (or any) | Up to you              | Optional teleop leader            |
| Orbbec Gemini 2          | pyorbbecsdk            | Eye-to-hand RGB-D camera          |
| NVIDIA Jetson Orin (or Apple Silicon Mac) | rfx + torch | Host running the policy / agent  |

Reference pipeline this project leans on:
[Seeed visual grasping demo (YOLO + depth)](https://wiki.seeedstudio.com/rebot_arm_b601_dm_grasping_demo/)
— same shape, with the YOLO detector replaced by Molmo + an `@rfx.skill` agent
loop, then later by a learned VLA.

## Repo layout

```
configs/                rfx RobotConfig YAMLs (rebot_b601_dm.yaml)
hardware/               rfx driver: rebot_driver.py + orbbec_camera.py
lib/                    geometry, grounding, config loader
skills/                 @rfx.skill atoms for the agent path
teleop/                 native demo recorder + record loop
policies/               VLA wrapper for rfx.deploy
tests/                  hw-free + hw-required smoke tests
infra/modal/            LEGACY: self-hosted Molmo on vLLM (optional grounding)
```

## Status

- [x] reBot driver + Orbbec adapter, mock + real, registered with rfx
- [x] Skill atoms and `app.py` agent entrypoint
- [x] reBot-native demo recorder (`teleop/recorder.py`)
- [ ] Real-hardware bring-up on Apple Silicon Mac / Jetson
- [ ] Eye-to-hand calibration script
- [ ] Leader-arm reader for `record_demos`
- [ ] VLA training stack pick + first checkpoint
