#!/usr/bin/env python3
"""Interactive 3-camera calibration for SO-101 (overhead, side, wrist) using an 11x8 (20mm) checkerboard.

Calibrates from scratch (ignoring old params):
  1. Intrinsics (K, dist) for overhead (camera1) and side (camera4) by moving/tilting the board.
  2. Intrinsics (K, dist) + Eye-in-Hand extrinsics for wrist (camera3) via automatic safe arm poses.
  3. Board-to-base transform (T_base_board) + tabletop height by touching 3 marked corners with torque off.
  4. Solves exact T_base_cam for overhead & side and saves harness/config/so101.calibration.json.

Usage:
  PYTHONPATH=harness/src ~/.local/share/so101-rua-venv/bin/python harness/scripts/calibrate_so101.py
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from rua_harness.real.so101.client import SO101BridgeClient
from rua_harness.real.so101.kinematics import SO101Kinematics

PATTERN = (11, 8)  # 12x9 squares -> 11x8 inner corners
SQUARE_M = 0.020   # 20 mm


def make_obj_points(pattern=PATTERN, square_m=SQUARE_M) -> np.ndarray:
    cols, rows = pattern
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_m)
    return objp


def detect_corners(rgb: np.ndarray, pattern=PATTERN) -> np.ndarray | None:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok or corners is None:
        return None
    return corners.astype(np.float32)


def canonicalize_corners(corners: np.ndarray, pattern=PATTERN) -> np.ndarray:
    """Ensure corner[0] is closest to top-left of the image so board axes are consistent."""
    cols, rows = pattern
    c0 = corners[0, 0]
    c_end = corners[-1, 0]
    if (c0[0] + c0[1]) > (c_end[0] + c_end[1]):
        return corners[::-1].copy()
    return corners


def rvec_tvec_to_T(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec.reshape(3)
    return T


def collect_fixed_intrinsics(bridge: SO101BridgeClient, target_count: int = 12) -> dict[str, dict]:
    print("\n=== 步骤 1/3：标定 overhead 和 side 相机内参 ===", flush=True)
    print(f"请手持标定板在桌面上方缓慢移动、倾斜（上下左右+不同倾角），各采集 {target_count} 帧。", flush=True)
    print("脚本会自动检测并抓拍，无需按键。\n", flush=True)

    objp = make_obj_points()
    collected = {"overhead": [], "side": []}
    img_sizes: dict[str, tuple[int, int]] = {}
    last_centers: dict[str, np.ndarray | None] = {"overhead": None, "side": None}
    last_time = {"overhead": 0.0, "side": 0.0}

    while any(len(v) < target_count for v in collected.values()):
        imgs, _ = bridge.images(["camera1", "camera4"], max_width=1280)
        mapping = {"overhead": imgs["camera1"], "side": imgs["camera4"]}
        now = time.monotonic()
        for cname, rgb in mapping.items():
            if len(collected[cname]) >= target_count:
                continue
            h, w = rgb.shape[:2]
            img_sizes[cname] = (w, h)
            if now - last_time[cname] < 0.9:
                continue
            corners = detect_corners(rgb)
            if corners is None:
                continue
            center = corners.mean(axis=0)[0]
            prev = last_centers[cname]
            if prev is not None and float(np.linalg.norm(center - prev)) < 18.0:
                continue
            collected[cname].append(corners)
            last_centers[cname] = center
            last_time[cname] = now
            print(
                f"  [抓拍] {cname}: {len(collected[cname])}/{target_count}  "
                f"(overhead={len(collected['overhead'])}, side={len(collected['side'])})",
                flush=True,
            )
        time.sleep(0.15)

    results = {}
    for cname in ("overhead", "side"):
        objpoints = [objp for _ in collected[cname]]
        rms, K, dist, _, _ = cv2.calibrateCamera(objpoints, collected[cname], img_sizes[cname], None, None)
        print(f"  [完成] {cname} 内参重投影误差 RMS = {rms:.3f} px (size={img_sizes[cname]})", flush=True)
        results[cname] = {
            "width": img_sizes[cname][0],
            "height": img_sizes[cname][1],
            "K": K.tolist(),
            "dist": dist.reshape(-1).tolist(),
            "rms_px": round(float(rms), 4),
        }
    return results


def collect_wrist_intrinsics(bridge: SO101BridgeClient, kin: SO101Kinematics) -> dict:
    print("\n=== 步骤 2/3：标定 wrist（腕部）相机内参 ===", flush=True)
    input("请把标定板平放在桌面中央，确保机械臂上方无遮挡后按 Enter 开始自动采集...")

    st = bridge.state()
    bounds = st["bounds_rad"]
    poses = [
        ([0.19, 0.00, 0.12], -75.0, 0.0),
        ([0.21, 0.04, 0.12], -75.0, 20.0),
        ([0.21, -0.04, 0.12], -75.0, -20.0),
        ([0.18, 0.03, 0.10], -80.0, 35.0),
        ([0.18, -0.03, 0.10], -80.0, -35.0),
        ([0.23, 0.00, 0.11], -70.0, 0.0),
        ([0.20, 0.06, 0.11], -72.0, 15.0),
        ([0.20, -0.06, 0.11], -72.0, -15.0),
        ([0.17, 0.00, 0.13], -65.0, 10.0),
        ([0.22, 0.02, 0.09], -82.0, -25.0),
    ]
    objp = make_obj_points()
    wrist_corners = []
    img_size = None
    try:
        for idx, (xyz, pitch, roll) in enumerate(poses, 1):
            try:
                q = kin.ik(xyz, pitch_deg=pitch, roll_deg=roll, current_q=st["joints_rad"], bounds=bounds)
            except ValueError:
                continue
            bridge.move_joints(q.tolist(), speed_rad_s=0.35, dry_run=False)
            time.sleep(0.35)
            imgs, st = bridge.images(["camera3"], max_width=1280)
            rgb = imgs["camera3"]
            img_size = (rgb.shape[1], rgb.shape[0])
            c = detect_corners(rgb)
            if c is not None:
                wrist_corners.append(c)
                print(f"  [wrist {idx}/{len(poses)}] 检测到角点 ({len(wrist_corners)} 有效)", flush=True)
            else:
                print(f"  [wrist {idx}/{len(poses)}] 未完整看到标定板，跳过", flush=True)
    finally:
        print("  返回安全起始位...", flush=True)
        bridge.home(speed_rad_s=0.35, dry_run=False)

    if len(wrist_corners) < 4:
        print("  [警告] wrist 有效帧不足 4 帧，暂跳过 wrist 内参。", flush=True)
        return {}
    rms, K, dist, _, _ = cv2.calibrateCamera([objp] * len(wrist_corners), wrist_corners, img_size, None, None)
    print(f"  [完成] wrist 内参重投影误差 RMS = {rms:.3f} px (size={img_size})", flush=True)
    return {
        "width": img_size[0],
        "height": img_size[1],
        "K": K.tolist(),
        "dist": dist.reshape(-1).tolist(),
        "rms_px": round(float(rms), 4),
    }


def calibrate_extrinsics(
    bridge: SO101BridgeClient,
    kin: SO101Kinematics,
    intrinsics: dict[str, dict],
    guide_dir: Path,
) -> dict:
    print("\n=== 步骤 3/3：标定 overhead & side 相机外参（Camera -> Base） ===", flush=True)
    input("保持标定板平放在桌面中央不动，机械臂停在起始位，按 Enter 拍摄参考图...")

    imgs, _ = bridge.images(["camera1", "camera4"], max_width=1280)
    objp = make_obj_points()
    T_cam_board: dict[str, np.ndarray] = {}
    guide_dir.mkdir(parents=True, exist_ok=True)

    for cname, bcam in [("overhead", "camera1"), ("side", "camera4")]:
        rgb = imgs[bcam]
        corners = detect_corners(rgb)
        if corners is None:
            raise RuntimeError(f"{cname} 未检测到标定板，请确保标定板完全在视野内且无遮挡")
        corners = canonicalize_corners(corners)
        K = np.asarray(intrinsics[cname]["K"], dtype=np.float64)
        dist = np.asarray(intrinsics[cname]["dist"], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(objp, corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError(f"{cname} solvePnP 失败")
        T_cam_board[cname] = rvec_tvec_to_T(rvec, tvec)

        if cname == "overhead":
            vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cols, rows = PATTERN
            idx_o, idx_x, idx_y = 0, cols - 1, (rows - 1) * cols
            for idx, label, color in [
                (idx_o, "1: Origin (0,0)", (0, 0, 255)),
                (idx_x, "2: +X (10,0)", (0, 255, 0)),
                (idx_y, "3: +Y (0,7)", (255, 128, 0)),
            ]:
                pt = tuple(int(round(v)) for v in corners[idx, 0])
                cv2.circle(vis, pt, 10, color, 2)
                cv2.putText(vis, label, (pt[0] + 12, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            guide_path = guide_dir / "board_corners_guide.jpg"
            cv2.imwrite(str(guide_path), vis)
            print(f"  已生成角点指引图: {guide_path}", flush=True)

    print("\n接下来关闭电机扭矩（仅松力，仍实时读取关节角），请你用手轻扶夹爪闭合尖端依次轻触标定板 3 个内角点：", flush=True)
    print("  1) 红圈角点 Origin (0, 0)  —— 俯视图最左上角的内角点", flush=True)
    print("  2) 绿圈角点 +X (10, 0)     —— 俯视图最右上角的内角点", flush=True)
    print("  3) 蓝圈角点 +Y (0, 7)      —— 俯视图最左下角的内角点", flush=True)
    input("准备好扶住机械臂防下坠后，按 Enter 松力...")
    bridge.stop(estop=True)

    touched = []
    for label in ["1) 红圈 Origin (0,0)", "2) 绿圈 +X (10,0)", "3) 蓝圈 +Y (0,7)"]:
        input(f"请将闭合的夹爪尖端轻触 {label}，稳住后按 Enter 记录...")
        st = bridge.state()
        xyz = np.asarray(kin.fk(st["joints_rad"])["xyz"], dtype=np.float64)
        touched.append(xyz)
        print(f"  记录 {label}: xyz={np.round(xyz, 4).tolist()}  q={[round(x, 3) for x in st['joints_rad']]}", flush=True)

    p_o, p_x, p_y = touched
    # Kabsch rigid alignment between board points [0,0,0], [10*0.02,0,0], [0,7*0.02,0] and touched base points
    cols, rows = PATTERN
    B = np.asarray([
        [0.0, 0.0, 0.0],
        [(cols - 1) * SQUARE_M, 0.0, 0.0],
        [0.0, (rows - 1) * SQUARE_M, 0.0],
    ], dtype=np.float64)
    P = np.asarray([p_o, p_x, p_y], dtype=np.float64)
    cB, cP = B.mean(axis=0), P.mean(axis=0)
    U, _, Vt = np.linalg.svd((B - cB).T @ (P - cP))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = cP - R @ cB
    T_base_board = np.eye(4, dtype=np.float64)
    T_base_board[:3, :3] = R
    T_base_board[:3, 3] = t
    fit_err = np.linalg.norm((R @ B.T).T + t - P, axis=1)
    print(f"  [完成] 3 点刚体拟合误差 (mm): {[round(float(e * 1000), 1) for e in fit_err]}", flush=True)
    print(f"  标定桌面高度 table_z_m ≈ {float(cP[2]):.4f} m", flush=True)

    out = {
        "table_z_m": round(float(cP[2]), 4),
        "T_base_board": T_base_board.tolist(),
        "cameras": {},
    }
    for cname in ("overhead", "side"):
        T_base_cam = T_base_board @ np.linalg.inv(T_cam_board[cname])
        out["cameras"][cname] = {
            **intrinsics[cname],
            "T_base_cam": T_base_cam.tolist(),
        }
    return out


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Calibrate SO-101 overhead, side, and wrist cameras")
    ap.add_argument("--robot-config", type=Path, default=root / "config/so101.example.json")
    ap.add_argument("--output", type=Path, default=root / "config/so101.calibration.json")
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--skip-wrist", action="store_true")
    args = ap.parse_args()

    rcfg = json.loads(args.robot_config.read_text())
    bridge = SO101BridgeClient(rcfg["bridge_url"], timeout_s=30.0)
    kin_cfg = rcfg.get("kinematics", {})
    kin = SO101Kinematics(
        r0=float(kin_cfg.get("r0", 0.0388)),
        z0=float(kin_cfg.get("z0", 0.1160)),
        l1=float(kin_cfg.get("l1", 0.1160)),
        l2=float(kin_cfg.get("l2", 0.1349)),
        l3=float(kin_cfg.get("l3", 0.1550)),
        pan_sign=float(kin_cfg.get("pan_sign", -1.0)),
    )

    intr = collect_fixed_intrinsics(bridge, target_count=args.samples)
    wrist_intr = {} if args.skip_wrist else collect_wrist_intrinsics(bridge, kin)
    calib = calibrate_extrinsics(bridge, kin, intr, root / "results/calib")
    if wrist_intr:
        calib["cameras"]["wrist"] = wrist_intr
    calib["pattern"] = list(PATTERN)
    calib["square_m"] = SQUARE_M

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(calib, indent=2))
    print(f"\n标定完成！已保存到: {args.output}", flush=True)
    print("提示：请将机械臂放回起始位后，重启 Orin 桥接或重新上力即可自动加载标定参数。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
