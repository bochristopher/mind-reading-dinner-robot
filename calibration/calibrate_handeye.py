"""Eye-to-hand calibration for the reBot + Orbbec Gemini 2.

Setup:
  * Orbbec Gemini 2 mounted in a fixed eye-to-hand position (looking at the table).
  * Print a ChArUco board (default 5x7 squares of 30 mm) and tape/clamp it
    to the reBot's gripper / end-effector.
  * Make sure REBOT_URDF is set so we can do FK at each pose.

Procedure:
  1. Move the arm (manually if you must — the script runs against whatever
     joint positions you read with motorbridge) to N varied poses inside the
     workspace.
  2. At each pose, press [c]apture: we grab a frame, detect the ChArUco board
     (giving T_cam_target), and read joint positions (giving T_base_gripper
     via Pinocchio FK).
  3. Press [s]olve when you have >= 8 captures: we run cv2.calibrateHandEye
     with the eye-to-hand convention (camera fixed in base frame).
  4. Output: calibration/T_base_cam.npy (4x4 homogeneous, base <- camera).

Press [q] at any time to abort. Output dir: calibration/

References:
  * OpenCV calibrateHandEye: https://docs.opencv.org/master/d9/d0c/group__calib3d.html
  * Tsai-Lenz solver is the default; it's robust for >= 8 well-distributed poses.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

OUT_PATH = REPO_ROOT / "calibration" / "T_base_cam.npy"


def make_charuco_board(squares_x: int, squares_y: int, square_m: float, marker_m: float):
    """Create a ChArUco board + ArUco dictionary."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard(
        size=(squares_x, squares_y),
        squareLength=square_m,
        markerLength=marker_m,
        dictionary=aruco_dict,
    )
    return board, aruco_dict


def detect_charuco(rgb: np.ndarray, board, aruco_dict, K: np.ndarray, dist: np.ndarray):
    """Run ArUco + ChArUco refinement, then solvePnP for T_cam_target.

    Returns (rvec, tvec) (3x1 each, OpenCV camera<-board) or None if not enough points.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detector = cv2.aruco.ArucoDetector(aruco_dict)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) < 4:
        return None

    ch_corners, ch_ids = cv2.aruco.interpolateCornersCharuco(
        markerCorners=corners, markerIds=ids, image=gray, board=board
    )
    if ch_ids is None or len(ch_ids) < 6:
        return None

    ok, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
        ch_corners, ch_ids, board, K, dist, None, None
    )
    if not ok:
        return None
    return rvec.reshape(3, 1), tvec.reshape(3, 1)


def fk_T_base_gripper(positions: np.ndarray) -> np.ndarray:
    """Forward kinematics from joint positions to gripper-tip pose.

    Returns 4x4 T_base_gripper. Requires REBOT_URDF set.
    """
    import pinocchio as pin

    urdf = os.environ.get("REBOT_URDF")
    if not urdf:
        raise RuntimeError("REBOT_URDF env var must point at the reBot URDF.")

    model = pin.buildModelFromUrdf(urdf)
    data = model.createData()
    q = np.zeros(model.nq)
    q[: len(positions)] = positions[: model.nq]
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)

    # Look up "end_link" — see note in test_pinocchio.py / URDF.
    for i, frame in enumerate(model.frames):
        if frame.name == "end_link":
            ee_id = i
            break
    else:
        raise RuntimeError("end_link frame not found in URDF")

    T = data.oMf[ee_id].homogeneous
    return np.asarray(T, dtype=np.float64)


def solve_eye_to_hand(
    R_base_gripper: list[np.ndarray],
    t_base_gripper: list[np.ndarray],
    R_cam_target: list[np.ndarray],
    t_cam_target: list[np.ndarray],
) -> np.ndarray:
    """Eye-to-hand: camera is fixed in BASE; board is rigidly on GRIPPER.

    OpenCV's calibrateHandEye is documented for the eye-IN-hand case. To use
    it for eye-to-hand we feed the inverse of T_base_gripper as the "gripper
    pose in robot base" (i.e., we treat the board on the gripper as the
    "gripper" rigid body, and the fixed camera as the eye). Equivalently we
    flip rotations and translations of T_base_gripper.
    """
    R_g2b = [R.T for R in R_base_gripper]
    t_g2b = [-R.T @ t for R, t in zip(R_base_gripper, t_base_gripper, strict=True)]

    R_cb, t_cb = cv2.calibrateHandEye(
        R_gripper2base=R_g2b,
        t_gripper2base=t_g2b,
        R_target2cam=R_cam_target,
        t_target2cam=t_cam_target,
        method=cv2.CALIB_HAND_EYE_TSAI,
    )
    T = np.eye(4)
    T[:3, :3] = R_cb
    T[:3, 3] = t_cb.reshape(3)
    return T


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--squares-x", type=int, default=5)
    parser.add_argument("--squares-y", type=int, default=7)
    parser.add_argument("--square-m", type=float, default=0.030, help="Square side, metres")
    parser.add_argument("--marker-m", type=float, default=0.022, help="ArUco marker side, metres")
    parser.add_argument("--mock", action="store_true", help="Use Mock camera + Mock arm")
    args = parser.parse_args(argv)

    from hardware.orbbec_camera import make_camera
    from hardware.rebot_driver import RebotRobot
    from lib.config import load_rebot_config

    cfg = load_rebot_config()
    cfg.hardware["mock"] = args.mock
    robot = RebotRobot(cfg)
    cam = robot.camera
    intr = cam.intrinsics()
    K = np.array([
        [intr.fx, 0, intr.cx],
        [0, intr.fy, intr.cy],
        [0, 0, 1],
    ], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)

    board, aruco_dict = make_charuco_board(
        args.squares_x, args.squares_y, args.square_m, args.marker_m
    )

    R_bg: list[np.ndarray] = []
    t_bg: list[np.ndarray] = []
    R_ct: list[np.ndarray] = []
    t_ct: list[np.ndarray] = []

    print(__doc__)
    print("\nKey commands: [c] capture pose, [s] solve, [q] quit\n")
    cv2.namedWindow("calibrate_handeye", cv2.WINDOW_NORMAL)

    try:
        while True:
            rgb = cam.capture_rgb()
            display = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
            cv2.putText(display, f"captures: {len(R_bg)} (need >= 8)",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("calibrate_handeye", display)
            key = cv2.waitKey(50) & 0xFF
            if key == ord("q"):
                print("Aborted.")
                return 1
            if key == ord("c"):
                pose = detect_charuco(rgb, board, aruco_dict, K, dist)
                if pose is None:
                    print("  [skip] ChArUco not detected in current frame")
                    continue
                rvec, tvec = pose
                R_target_cam, _ = cv2.Rodrigues(rvec)
                positions = robot.observe()["positions"]
                try:
                    T_bg = fk_T_base_gripper(positions)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [skip] FK failed: {exc}")
                    continue
                R_bg.append(T_bg[:3, :3])
                t_bg.append(T_bg[:3, 3].reshape(3, 1))
                R_ct.append(R_target_cam)
                t_ct.append(tvec)
                print(f"  [ok] capture {len(R_bg)} ({len(positions)} joints)")
            if key == ord("s"):
                if len(R_bg) < 8:
                    print(f"  Need >= 8 captures, have {len(R_bg)}.")
                    continue
                T_base_cam = solve_eye_to_hand(R_bg, t_bg, R_ct, t_ct)
                np.save(OUT_PATH, T_base_cam)
                print("\n  T_base_cam =")
                with np.printoptions(precision=4, suppress=True):
                    print(T_base_cam)
                print(f"\n  Saved to {OUT_PATH}")
                return 0
    finally:
        cv2.destroyAllWindows()
        robot.disconnect()


if __name__ == "__main__":
    sys.exit(main())
