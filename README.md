# Mind-Reading Dinner Robot — Intel Mac branch

Type a natural-language hint ("the spicy one"), and the **Seeed reBot-DevArm
B601-DM** picks the right object off the dinner table. Camera is an Orbbec
Gemini 2 (eye-to-hand) and motor control is via Seeed's Motorbridge dongle
over Damiao CAN.

This branch is the **`intel-mac-native`** stack: every dependency installs
on Intel macOS / Python 3.12. No `rfx-sdk`, no PyTorch — both refuse to
ship Intel-mac wheels in 2026. The control surface is rebuilt natively:
plain Python skills + Anthropic tool-use loop.

> **Other branch:** `main` carries the rfx-shaped variant (`rfx.Agent`,
> `rfx.deploy`) for Apple Silicon / Linux. Both branches share `hardware/`,
> `configs/`, `lib/geometry.py` shapes — you can rebase across them.

## Architecture

```
                       configs/rebot_b601_dm.yaml
                       (joints + CAN ids, camera, pick zone, channel)
                                  |
                                  v
                       lib/config.load_rebot_config()
                                  |
                                  v
                       hardware/RebotRobot(config)
                          +-- MotorbridgeBackend  <- real Damiao CAN
                          +-- MockBackend         <- in-memory simulator
                                  |
              +-------------------+-------------------+
              |                                       |
              v                                       v
    skills/dinner_skills.build_skills(robot)   teleop/record_demos
    [home, look_at_table, find_object,         (mock-runnable today,
     pick_at_last_target, gripper, status]      real once leader plugs)
              |
              v
    lib.agent.MindReadingAgent(skills=...)
    Anthropic tool-use loop -- no rfx, no torch
              |
              v
    agent.execute("the spicy one")
```

## Platform

| Layer            | Intel mac branch (this one) | `main` branch              |
| ---------------- | --------------------------- | -------------------------- |
| Python           | 3.12                        | 3.13                       |
| Robot interface  | native `RebotRobot` class   | `rfx.RealRobot` driver     |
| Agent loop       | `lib.agent.MindReadingAgent` (Anthropic SDK direct) | `rfx.Agent` |
| VLA training     | not on this branch          | `rfx.deploy` artifact path |
| Datasets         | reBot-native JSONL + .npy   | reBot-native JSONL + .npy  |

## One-time setup

```bash
git clone https://github.com/bochristopher/mind-reading-dinner-robot.git
cd mind-reading-dinner-robot
git checkout intel-mac-native

python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt   # installs everything except motorbridge
```

### motorbridge (Intel mac requires a one-time Rust build)

Wheels for `motorbridge` exist for Linux x86_64/aarch64, Apple Silicon, and
Windows. **Not Intel macOS** — build the Rust ABI from source:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
git clone https://github.com/tianrking/motorbridge.git ~/code/motorbridge
cd ~/code/motorbridge
cargo build -p motor_abi --release
cargo build -p ws_gateway --release

cd /Users/boredfearn/mind-reading-dinner-robot
source venv/bin/activate
MOTORBRIDGE_LIB=$HOME/code/motorbridge/target/release/libmotor_abi.dylib \
  MOTORBRIDGE_WS_GATEWAY_BIN=$HOME/code/motorbridge/target/release/ws_gateway \
  pip install motorbridge
```

Once a wheel is built and cached locally, `pip install motorbridge` works
in any new venv on the same machine.

### pyorbbecsdk (camera, build from source)

```bash
git clone https://github.com/orbbec/pyorbbecsdk.git
cd pyorbbecsdk
pip install -r requirements.txt
mkdir build && cd build
cmake -Dpybind11_DIR=$(pybind11-config --cmakedir) ..
make -j4
make install
```

### URDF for FK/IK

```bash
git clone https://github.com/vectorBH6/reBotArm_control_py.git ~/code/reBotArm_control_py
echo 'export REBOT_URDF=~/code/reBotArm_control_py/urdf/reBot-DevArm_fixend_description/urdf/reBot-DevArm_fixend.urdf' >> ~/.zshrc
source ~/.zshrc
```

### `.env`

```bash
cp .env.example .env
# Fill in: ANTHROPIC_API_KEY (required for the agent)
#          MOLMO_ENDPOINT_URL/MOLMO_API_KEY (optional for grounding)
#          REBOT_URDF (optional; used by FK/IK)
```

## First-time bring-up

```bash
# 1. Hardware diagnostics — run this every time you reconnect anything
python scripts/setup_check.py
```

The check walks five components and prints pass/fail per component:

```
[1/5] Python + packages          ok
[2/5] Orbbec Gemini 2            warn  (build pyorbbecsdk to use real)
[3/5] reBot follower             ok    (7 motors on /dev/cu.usbmodem...)
[4/5] SO-101 leader              warn  (no /dev/cu.wchusbserial* — install WCH driver)
[5/5] Kinematics + URDF          ok    (loaded reBot-DevArm URDF)
```

```bash
# 2. Mock smoke tests — should all pass with no hardware connected
python -m pytest tests/test_rebot_driver.py tests/test_geometry.py -v

# 3. Eye-to-hand calibration (camera fixed in base frame, ChArUco on gripper)
#    Print a 5x7 ChArUco board, tape it to the gripper, then:
python calibration/calibrate_handeye.py
# Capture >= 8 varied poses, press [s] to solve.
# Output: calibration/T_base_cam.npy  (gitignored)
```

## Run the demo

```bash
# Mock — no hardware required
python app.py --mock "the spicy one"
python app.py --mock --interactive

# Real hardware — only after setup_check.py is green
python app.py "the spicy one"
python app.py --verbose --interactive
```

Under the hood:

1. `app.py` loads `configs/rebot_b601_dm.yaml` -> `RebotRobot(config)`.
2. `skills.build_skills(robot)` returns plain Python callables.
3. `lib.agent.MindReadingAgent(skills=...)` converts each callable's
   docstring + type hints into an Anthropic tool spec, and runs the
   tool-use loop.
4. The LLM calls `look_at_table` -> `find_object("the spicy one")` ->
   `pick_at_last_target()`, and you get a 1-2 sentence summary back.

## Demo recording (for later VLA training)

```bash
# Mock loop (validates the recorder)
python -m teleop.record_demos --mock --episodes 3 --duration 5

# Real teleop, after you wire up a leader reader:
python -m teleop.record_demos --episodes 50 --duration 20 --leader-port /dev/cu.wchusbserial...
```

Datasets land in `datasets/dinner-demos/` as JSON Lines + `.npy` frames.
Train on a Linux/CUDA box or Apple Silicon Mac (this branch can't train —
no torch). See `policies/vla_policy.py`.

## Hardware reference

| Component                | Driver                    | macOS device                              |
| ------------------------ | ------------------------- | ----------------------------------------- |
| reBot B601-DM            | motorbridge (`from_dm_serial`) | `/dev/cu.usbmodemXXXXXXXXXXX`        |
| Orbbec Gemini 2          | pyorbbecsdk               | (USB; vendor 0x2bc5)                      |
| SO-101 leader (optional) | pyserial / Feetech SDK    | `/dev/cu.wchusbserialXXXX` (WCH CH340)    |
| CANable v2 (optional)    | python-can[gs_usb]        | (only if you don't have Motorbridge dongle) |

If macOS doesn't show your CH340-based device under `/dev/cu.wchusbserial*`,
install the [WCH USB serial driver](https://www.wch-ic.com/downloads/CH34XSER_MAC_ZIP.html).

## Repo layout

```
configs/                 rebot_b601_dm.yaml (joints, CAN ids, channel)
hardware/                native robot + camera adapters (no rfx)
  rebot_driver.py        MotorbridgeBackend + MockBackend
  orbbec_camera.py       OrbbecGemini2 + MockRgbdCamera
lib/
  agent.py               native Anthropic tool-use loop
  config.py              YAML -> RobotConfig dataclass
  geometry.py            pixel <-> camera <-> base + pick-zone safety
  grounding.py           Molmo VLM client (optional)
skills/dinner_skills.py  plain Python skills (auto-converted to tools)
calibration/
  calibrate_handeye.py   ChArUco eye-to-hand calibration UI
  T_base_cam.npy         <- generated, gitignored
scripts/
  setup_check.py         hardware connection diagnostics
teleop/                  reBot-native demo recorder + record loop
policies/vla_policy.py   training-time deploy stub (not on this branch)
tests/                   hw-free + hw-required smoke tests
infra/modal/             LEGACY: self-hosted Molmo on vLLM (optional)
```

## Status (intel-mac-native)

- [x] motorbridge wheel built locally; setup_check confirms 7-motor handshake
- [x] Native `RebotRobot` (motorbridge + mock backends), all mock tests green
- [x] Native Anthropic tool-use agent + dinner skills
- [x] ChArUco eye-to-hand calibration script
- [x] reBot-native demo recorder
- [x] Pinocchio FK/IK on the reBot URDF (16 frames, 6 DOF)
- [ ] pyorbbecsdk built (camera plugged in but driver not built yet)
- [ ] WCH driver for SO-101 leader (USB enumerates, no /dev node yet)
- [ ] First successful real-hardware pick
