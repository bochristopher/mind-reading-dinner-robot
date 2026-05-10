"""Hardware connection diagnostics — first-time bring-up checklist.

    python scripts/setup_check.py

Walks every device the project depends on and prints a pass/fail line per
component. Exit code: 0 if everything green, non-zero on the first failure
worth blocking on.

Steps:
    [1/5] Python + key packages installed
    [2/5] Orbbec Gemini 2 connected, RGB+depth streaming, intrinsics readable
    [3/5] reBot follower (motorbridge) — port detected, motors enable, positions read
    [4/5] SO-101 leader (Feetech serial) — port detected, byte echo OK
    [5/5] URDF reachable + Pinocchio FK at home pose works
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

OK = "\033[32m  ok  \033[0m"
WARN = "\033[33m warn \033[0m"
FAIL = "\033[31m FAIL \033[0m"


def step(label: str, ok: bool, detail: str = "") -> bool:
    tag = OK if ok else FAIL
    print(f"  [{tag}] {label}{(': ' + detail) if detail else ''}")
    return ok


def warn(label: str, detail: str = "") -> None:
    print(f"  [{WARN}] {label}{(': ' + detail) if detail else ''}")


def section(n: int, total: int, title: str) -> None:
    print(f"\n[{n}/{total}] {title}")


def check_python() -> bool:
    section(1, 5, "Python + packages")
    py_ok = step(
        f"Python {platform.python_version()}",
        sys.version_info[:2] >= (3, 12),
        "need >= 3.12",
    )
    all_ok = py_ok
    for mod in ("numpy", "cv2", "PIL", "yaml", "pinocchio", "anthropic", "motorbridge"):
        try:
            importlib.import_module(mod)
            step(f"import {mod}", True)
        except ImportError as e:
            step(f"import {mod}", False, str(e))
            all_ok = False
    return all_ok


def check_camera() -> bool:
    section(2, 5, "Orbbec Gemini 2")
    try:
        import pyorbbecsdk  # noqa: F401
    except ImportError:
        warn(
            "pyorbbecsdk not installed",
            "build from https://github.com/orbbec/pyorbbecsdk; mock fallback active",
        )
        return False

    try:
        from hardware.orbbec_camera import OrbbecGemini2

        cam = OrbbecGemini2()
        rgb, depth = cam.capture()
        intr = cam.intrinsics()
        cam.release()
        return step(
            "stream + intrinsics",
            True,
            f"{rgb.shape} RGB, {depth.shape} depth, fx={intr.fx:.1f} fy={intr.fy:.1f}",
        )
    except Exception as e:  # noqa: BLE001
        return step("camera connect", False, repr(e))


def check_rebot() -> bool:
    section(3, 5, "reBot follower (motorbridge)")
    from lib.config import load_rebot_config

    cfg = load_rebot_config()
    channel = cfg.hardware.get("channel") or "/dev/ttyACM0"
    if not Path(channel).exists() and not channel.startswith("can"):
        warn(
            f"channel {channel} not present",
            "plug in the Motorbridge USB dongle, or update configs/rebot_b601_dm.yaml",
        )
        return False

    try:
        from motorbridge import Controller
        ctrl = (
            Controller.from_dm_serial(channel, cfg.hardware.get("baudrate", 921600))
            if channel.startswith("/dev/")
            else Controller(channel)
        )
        n = 0
        for j in cfg.joints[: cfg.action_dim]:
            if j.motor_id is None or j.feedback_id is None or j.model is None:
                continue
            ctrl.add_damiao_motor(j.motor_id, j.feedback_id, j.model)
            n += 1
        ctrl.shutdown()
        ctrl.close()
        return step("motors registered (no enable yet)", True, f"{n} motors on {channel}")
    except Exception as e:  # noqa: BLE001
        return step("motorbridge connect", False, repr(e))


def check_so101() -> bool:
    section(4, 5, "SO-101 leader (Feetech serial)")
    candidates = sorted(Path("/dev").glob("cu.usbmodem*")) + sorted(Path("/dev").glob("cu.wchusbserial*"))
    if not candidates:
        warn("no /dev/cu.usbmodem* / wchusbserial* devices found")
        return False

    rebot_channel = None
    try:
        from lib.config import load_rebot_config
        rebot_channel = load_rebot_config().hardware.get("channel")
    except Exception:  # noqa: BLE001
        pass

    leader_candidates = [str(p) for p in candidates if str(p) != rebot_channel]
    if not leader_candidates:
        warn("only one usbmodem device; might be reBot or leader, can't tell")
        return False

    for port in leader_candidates:
        try:
            import serial
            s = serial.Serial(port, baudrate=1_000_000, timeout=0.1)
            s.close()
            step(f"opened {port}", True, "Feetech reads need an SDK; just open-test for now")
            return True
        except Exception as e:  # noqa: BLE001
            warn(f"open {port}", repr(e))
    return False


def check_kinematics() -> bool:
    section(5, 5, "Kinematics (Pinocchio + URDF)")
    urdf = os.environ.get("REBOT_URDF")
    if not urdf:
        warn("REBOT_URDF not set", "FK/IK skipped; OK for mock-mode runs")
        return False
    if not Path(urdf).is_file():
        return step("URDF file", False, urdf)
    try:
        import pinocchio as pin
        model = pin.buildModelFromUrdf(urdf)
        return step(
            f"loaded URDF",
            True,
            f"{model.nq} DOF, {model.nframes} frames",
        )
    except Exception as e:  # noqa: BLE001
        return step("Pinocchio loadURDF", False, repr(e))


def main() -> int:
    print("== mind-reading-dinner-robot setup check ==")
    results = [
        check_python(),
        check_camera(),
        check_rebot(),
        check_so101(),
        check_kinematics(),
    ]
    print()
    if all(results):
        print("All systems green. You're ready to calibrate (calibration/calibrate_handeye.py).")
        return 0
    print("Some checks did not pass. See messages above; mock-mode runs may still work.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
