#!/usr/bin/env python3
"""Hardware-free smoke test: load the reBot URDF, do FK at home pose, solve
IK for a sample 3D target, optionally visualise in MeshCat.

Usage:
    # Once you have the URDF (see step 1 below):
    export REBOT_URDF=/path/to/reBotArm_control_py/urdf/reBot_B601_DM.urdf
    python tests/test_pinocchio.py

This test does NOT need the arm or the camera connected. Its purpose is to
verify that:
    1. Pinocchio can load the reBot model.
    2. Forward kinematics gives a sensible end-effector pose at the home config.
    3. Inverse kinematics converges for a 3D target inside the workspace.

Step 1 (one-time): get the URDF.
    git clone https://github.com/vectorBH6/reBotArm_control_py.git \
        ~/code/reBotArm_control_py
    export REBOT_URDF=~/code/reBotArm_control_py/urdf/reBot_B601_DM.urdf
"""

import os
import sys

import numpy as np

try:
    import pinocchio as pin
except ImportError:
    print(
        "ERROR: pinocchio not installed. Run `pip install -r requirements.txt`.",
        file=sys.stderr,
    )
    sys.exit(1)


URDF_ENV = "REBOT_URDF"

# End-effector frame name; adjust to whatever the reBot URDF actually calls
# the gripper TCP. Common names: "gripper_tcp", "tool0", "ee_link", "tcp".
EE_FRAME_CANDIDATES = (
    "end_link",  # reBot-DevArm_fixend.urdf
    "gripper_tcp",
    "tool0",
    "ee_link",
    "tcp",
    "tool_frame",
)


def _resolve_urdf_path() -> str:
    path = os.environ.get(URDF_ENV)
    if not path:
        print(
            f"ERROR: set {URDF_ENV} to the reBot URDF path. See top-of-file "
            "instructions for how to get it.",
            file=sys.stderr,
        )
        sys.exit(1)
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        print(f"ERROR: URDF not found at {path}", file=sys.stderr)
        sys.exit(1)
    return path


def _find_ee_frame_id(model) -> int:
    for name in EE_FRAME_CANDIDATES:
        if model.existFrame(name):
            return model.getFrameId(name)
    print(
        "ERROR: could not find end-effector frame. Frames in URDF:",
        file=sys.stderr,
    )
    for f in model.frames:
        print(f"  - {f.name}", file=sys.stderr)
    print(
        f"\nEdit EE_FRAME_CANDIDATES in {__file__} to include the right name.",
        file=sys.stderr,
    )
    sys.exit(1)


def solve_ik(
    model,
    data,
    ee_id: int,
    target_xyz: np.ndarray,
    q0: np.ndarray,
    max_iters: int = 200,
    tol: float = 1e-4,
    damping: float = 1e-6,
) -> tuple[np.ndarray, bool]:
    """Damped pseudoinverse IK for position-only targets.

    Solves min ||p_ee(q) - target|| with Levenberg-Marquardt.
    """
    q = q0.copy()
    for _ in range(max_iters):
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacement(model, data, ee_id)
        p = data.oMf[ee_id].translation
        err = target_xyz - p
        if np.linalg.norm(err) < tol:
            return q, True
        J = pin.computeFrameJacobian(
            model, data, q, ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:3, :]
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), err)
        q = pin.integrate(model, q, dq)
    return q, False


def main():
    urdf = _resolve_urdf_path()
    print(f"Loading URDF: {urdf}")
    model = pin.buildModelFromUrdf(urdf)
    data = model.createData()
    print(f"  nq={model.nq}  nv={model.nv}  joints={model.njoints}")

    ee_id = _find_ee_frame_id(model)
    print(f"  end-effector frame: {model.frames[ee_id].name} (id={ee_id})")

    q_home = pin.neutral(model)
    pin.forwardKinematics(model, data, q_home)
    pin.updateFramePlacement(model, data, ee_id)
    p_home = data.oMf[ee_id].translation
    print(f"FK at home: ee position = {p_home}")

    # Pick something inside the reBot's workspace: 30 cm forward, 20 cm up.
    target = np.array([0.30, 0.0, 0.20])
    print(f"\nIK target: {target}")
    q_sol, ok = solve_ik(model, data, ee_id, target, q_home)
    pin.forwardKinematics(model, data, q_sol)
    pin.updateFramePlacement(model, data, ee_id)
    p_sol = data.oMf[ee_id].translation
    print(f"IK {'converged' if ok else 'DID NOT converge'} (residual "
          f"{np.linalg.norm(p_sol - target) * 1000:.2f} mm)")
    print(f"  q (rad): {np.array2string(q_sol, precision=3)}")
    print(f"  ee pos:  {p_sol}")

    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
