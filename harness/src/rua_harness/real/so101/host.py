"""Host-side robot.* for SO-101 via the Orin ROS 2 HTTP bridge.

SO101Host is only the coordinator (state, task card, tool whitelist, dispatch); the capabilities live in:
  vision.py  - cameras, calibration geometry, detect_objects, look
  motion.py  - goto / move_joints / gripper / ready / home / wait
  policy.py  - run_policy and the collect-all monitor
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ...errors import Refused
from ...kernel.host import CallFailed, Stop
from .client import BridgeError, SO101BridgeClient
from .kinematics import SO101Kinematics
from .motion import GRIP_WORDS, MotionMixin  # noqa: F401
from .policy import BREAD_START_POSITION, COLLECT_ALL_BREAD_TASK, PolicyMixin  # noqa: F401
from .vision import (  # noqa: F401
    BRIDGE_TO_CAM, CAM_TO_BRIDGE, CAMERA_ALIASES, CANONICAL_CAMS, VisionMixin,
)

PUBLIC = (
    "state",
    "task",
    "look",
    "image",
    "detect_objects",
    "to_world",
    "to_pixel",
    "goto",
    "move_joints",
    "gripper",
    "ready",
    "home",
    "run_policy",
    "wait",
)
VLA_PUBLIC = (
    "state",
    "task",
    "look",
    "image",
    "home",
    "run_policy",
    "wait",
)
NO_VLA_PUBLIC = tuple(name for name in PUBLIC if name != "run_policy")


class SO101Host(VisionMixin, MotionMixin, PolicyMixin):
    def __init__(
        self,
        bridge: SO101BridgeClient,
        instruction: str,
        *,
        allow_motion: bool = False,
        step_limit: int = 200,
        kinematics: SO101Kinematics | None = None,
        min_z_m: float = 0.015,
        gripper_max_opening: float = 0.65,
        default_speed_rad_s: float = 0.45,
        max_image_width: int = 640,
        ready_xyz: list[float] | None = None,
        ready_pitch_deg: float = -80.0,
        calibration_path: Path | str | None = None,
        policy_config: dict[str, Any] | None = None,
        vla_only: bool = False,
        zones: dict[str, list[float]] | None = None,
        auto_attach_after_policy: bool = True,
        check_bread=None,
        check_table_cleared=None,
        check_side_jaw=None,
        check_grasp_held=None,
        stop_requested=lambda: False,
        attach=lambda *a: None,
        log=lambda e: None,
        record_state=lambda e: None,
    ):
        self.bridge = bridge
        self.instruction = instruction
        self.allow_motion = bool(allow_motion)
        self.step = 0
        self.step_limit = int(step_limit)
        self.kin = kinematics or SO101Kinematics()
        self.min_z_m = float(min_z_m)
        self.gripper_max_opening = float(np.clip(gripper_max_opening, 0.2, 1.0))
        self.default_speed_rad_s = float(default_speed_rad_s)
        self.max_image_width = int(max_image_width)
        self.ready_xyz = list(ready_xyz or [0.20, 0.0, 0.10])
        self.ready_pitch_deg = float(ready_pitch_deg)
        self.attach = attach
        self.log = log
        self.record_state = record_state
        self.scene = None  # No SAM3 in this backend
        self._last_images: dict[str, np.ndarray] = {}
        self._last_state: dict[str, Any] = {}
        self.calibration: dict[str, Any] | None = None
        if calibration_path is not None and Path(calibration_path).is_file():
            self.calibration = json.loads(Path(calibration_path).read_text())
        self.policy_config: dict[str, Any] = dict(policy_config or {})
        self.policy_enabled = bool(self.policy_config) and bool(self.policy_config.get("enabled", True))
        self.vla_only = bool(vla_only)
        if self.vla_only and not self.policy_enabled:
            raise ValueError("vla_only=True cannot be combined with policy.enabled=False")
        self.zones: dict[str, list[float]] = {
            str(k).strip().lower(): [float(v) for v in box]
            for k, box in (zones or {}).items()
            if isinstance(box, (list, tuple)) and len(box) == 4
        }
        self.auto_attach_after_policy = bool(auto_attach_after_policy)
        self.check_bread = check_bread
        self.check_table_cleared = check_table_cleared
        self.check_side_jaw = check_side_jaw
        self.check_grasp_held = check_grasp_held
        self._needs_grasp_verify = False
        self._last_grasp_status: str | None = None
        self.stop_requested = stop_requested
        self.refresh()

    @property
    def over(self) -> bool:
        return self.step >= self.step_limit


    @property
    def control_mode(self) -> str:
        if self.vla_only:
            return "vla_only"
        if not self.policy_enabled:
            return "no_vla"
        return "hybrid"

    @property
    def available_tools(self) -> tuple[str, ...]:
        if self.vla_only:
            return VLA_PUBLIC
        if not self.policy_enabled:
            return NO_VLA_PUBLIC
        return PUBLIC

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        if name not in PUBLIC:
            raise CallFailed("RobotError", f"No SO-101 tool {name!r}")
        if self.vla_only and name not in VLA_PUBLIC:
            raise CallFailed(
                "NotExecuted",
                f"VLA-only mode: robot.{name}() is disabled; use robot.run_policy(...), robot.look(), or robot.home().",
            )
        if not self.policy_enabled and name not in NO_VLA_PUBLIC:
            raise CallFailed(
                "NotExecuted",
                f"No-VLA mode: robot.{name}() is disabled; use robot.detect_objects(), robot.to_world(), "
                "robot.goto(), robot.move_joints(), robot.gripper(), robot.ready(), and robot.home().",
            )
        if self.over:
            raise Stop("Action budget exhausted")
        try:
            return getattr(self, name)(*args, **kwargs)
        except Refused as exc:
            raise CallFailed("NotExecuted", str(exc)) from exc
        except (ValueError, TypeError) as exc:
            raise CallFailed("ValueError", str(exc)) from exc
        except (BridgeError, RuntimeError, TimeoutError) as exc:
            raise CallFailed("RobotError", str(exc)) from exc


    def state(self) -> dict:
        st = self.bridge.state()
        self._last_state = st
        fk = self.kin.fk(st["joints_rad"])
        res = {
            "robot": "SO-101 (5-DOF + gripper)",
            "frame": "base (+X forward, +Y left, +Z up, metres)",
            "xyz": fk["xyz"],
            "yaw_deg": fk["yaw_deg"],
            "pitch_deg": fk["pitch_deg"],
            "roll_deg": fk["roll_deg"],
            "joints_rad": [round(x, 4) for x in st["joints_rad"]],
            "joint_names": st["joint_names"],
            "bounds_rad": [round(x, 4) for x in st["bounds_rad"]],
            "gripper_opening": round(float(st["gripper_opening"]), 3),
            "read_only": not self.allow_motion,
            "bridge_armed": bool(st.get("armed", False)),
            "step": self.step,
            "step_limit": self.step_limit,
        }
        for key in ("efforts", "loads", "currents", "gripper_load", "gripper_current"):
            if key in st and st[key] is not None:
                res[key] = st[key]
        self.record_state(res)
        return res

    def task(self) -> dict:
        cal_cams = list((self.calibration or {}).get("cameras", {}).keys())
        cal_msg = (
            f"Calibrated cameras: {cal_cams}, table_z_m={self.calibration.get('table_z_m')}. "
            "Use robot.look('all', grid=True) + robot.to_world('overhead', (u, v)) or pair=('side', (u2, v2)) for exact 3D xyz."
            if self.calibration
            else "No hand-eye calibration and no SAM3. Use visual closed-loop relative moves (goto(by=...) / move_joints)."
        )
        return {
            "instruction": self.instruction,
            "robot": "SO-101 (5-DOF arm + gripper)",
            "mode": self.control_mode,
            "available_tools": list(self.available_tools),
            "cameras": {
                "overhead": "camera1 (top-down view of table, white tray on left, green tray on right, arm at bottom)",
                "wrist": "camera3 (eye-in-hand camera looking at gripper jaws)",
                "side": "camera4 (right-side oblique view from green tray side)",
            },
            "zones": list(self.zones.keys()),
            "calibration": cal_msg,
            "calibrated": self.calibration is not None,
            "table_z_m": None if not self.calibration else self.calibration.get("table_z_m"),
            "min_z_m": self.min_z_m,
            "policy": (
                {
                    "name": self.policy_config.get("name", "pi05"),
                    "host": self.policy_config.get("host", "192.168.1.66"),
                    "port": int(self.policy_config.get("port", 8010)),
                    "tasks": list(self.policy_config.get("tasks", [])),
                }
                if self.policy_enabled
                else None
            ),
            "read_only": not self.allow_motion,
            "step": self.step,
            "step_limit": self.step_limit,
        }
