# Mind-Reading Dinner Robot

Type a natural-language hint ("the spicy one"), robotic arm picks the right object
from the table. Zero-shot semantic grounding via Molmo 7B-D, no fine-tuning.

## Architecture

```
typed hint -> Molmo 7B-D (self-hosted on Modal) -> 2D keypoint -> depth lookup (D435i)
  -> 3D camera coords -> hand-eye transform -> 3D robot base coords
  -> scripted pick (pre-grasp -> grasp -> lift -> present)
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # paste your HF_TOKEN, fill MOLMO_* after deploying
```

Molmo isn't on HuggingFace's serverless Inference API, so we self-host it on
Modal via vLLM. One-time deploy (~5 min, scales to zero when idle):

```bash
pip install -r infra/modal/requirements.txt
modal token new
modal secret create molmo-secrets HF_TOKEN="$HF_TOKEN" MOLMO_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
modal deploy infra/modal/molmo_vllm.py
```

Copy the printed URL + API key into `.env` (`MOLMO_ENDPOINT_URL`,
`MOLMO_API_KEY`). See [`infra/modal/README.md`](infra/modal/README.md) for
details, costs, and tuning.

## Smoke tests

Hardware-free (run any time):

```bash
# Geometry math — pixel/depth -> camera -> base, pick-zone safety
python tests/test_geometry.py

# Molmo grounding — needs MOLMO_ENDPOINT_URL + MOLMO_API_KEY in .env
python tests/test_molmo.py tests/sample.jpg "the red one"

# Pinocchio FK/IK on the reBot URDF — needs the URDF, no arm
git clone https://github.com/vectorBH6/reBotArm_control_py.git ~/code/reBotArm_control_py
export REBOT_URDF=~/code/reBotArm_control_py/urdf/reBot_B601_DM.urdf
python tests/test_pinocchio.py
```

Hardware required:

```bash
# Orbbec Gemini 2 — live RGB+depth, click to print depth + 3D point in cam frame
python tests/test_camera.py

# Arm — home -> small square -> home (Motorbridge, Damiao CAN)
python tests/test_arm.py
```

## Calibration (fixed camera, eye-to-hand)

```bash
# Print a ChArUco board, attach to gripper, run:
python calibration/calibrate_handeye.py
# Produces calibration/T_base_cam.npy
```

## Demo

```bash
python demo.py
```

Objects on table (swap these for your set):
- Hot sauce bottle
- Jam jar
- Salt shaker
- Banana

Type a hint like "the one I'd put on toast" and watch it pick the jam.

## Hardware

- Seeed reBot B601-DM (6-DOF + Damiao CAN gripper) — driver: [Motorbridge](https://motorbridge.seeedstudio.com); kinematics: [vectorBH6/reBotArm_control_py](https://github.com/vectorBH6/reBotArm_control_py) (Pinocchio)
- Orbbec Gemini 2 (fixed mount, eye-to-hand, looking down at workspace) — driver: [pyorbbecsdk](https://github.com/orbbec/pyorbbecsdk)
- NVIDIA Jetson Orin (host)
- Cloud GPU for Molmo inference (self-hosted on Modal via vLLM)

Reference pipeline this project leans on:
[Seeed visual grasping demo (YOLO + depth)](https://wiki.seeedstudio.com/rebot_arm_b601_dm_grasping_demo/)
— same pipeline, with `yolo.detect()` replaced by `lib.grounding.ground()`.
