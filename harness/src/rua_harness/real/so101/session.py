"""RuaHarness Session and CLI entry point for real SO-101 via Orin ROS 2 HTTP bridge."""
from __future__ import annotations

import argparse
import copy
import json
import threading
from pathlib import Path


from ...runtime.session import Session
from ...vision import overlay
from .checks import ChecksMixin
from .client import SO101BridgeClient
from .host import CANONICAL_CAMS, SO101Host
from .kinematics import SO101Kinematics


class SO101Session(ChecksMixin, Session):
    bench = "so101"
    proxy = "rua_harness.real.so101.proxy"
    deadline_budgets = 1

    def __init__(
        self,
        robot_config: dict,
        instruction: str,
        *,
        name: str = "so101",
        allow_motion: bool = False,
        step_limit: int = 200,
        prompt_variant: str | None = None,
    ):
        super().__init__({"task_name": name})
        self.robot_config = dict(robot_config)
        self._instruction = instruction
        self.allow_motion = bool(allow_motion)
        self._step_limit = int(step_limit)
        self._prompt_variant_override = prompt_variant
        self.bridge: SO101BridgeClient | None = None
        self.host: SO101Host | None = None
        self.rec = None
        self._check_gateways_lock = threading.Lock()
        self._check_gateways: set = set()


    def _policy_enabled(self) -> bool:
        policy = self.robot_config.get("policy")
        return bool(policy) and bool(policy.get("enabled", True))

    def prompt_variant(self) -> str | None:
        if self._prompt_variant_override is not None:
            return None if self._prompt_variant_override in ("", "default") else self._prompt_variant_override
        return None if self._policy_enabled() else "no_vla"

    def record_name(self) -> str:
        return f"so101-{self.info['task_name']}"

    def open(self, settings, rec, attach) -> None:
        self.rec = rec
        url = self.robot_config["bridge_url"]
        self.bridge = SO101BridgeClient(url, timeout_s=float(self.robot_config.get("timeout_s", 30.0)))
        health = self.bridge.health()
        rec.event({"kind": "so101_bridge_health", "url": url, "health": health})
        if self.allow_motion and not health.get("armed", False):
            raise RuntimeError(
                f"Session requested --allow-motion, but Orin bridge at {url} is not armed "
                "(restart Orin bridge with --allow-motion)."
            )
        kin_cfg = self.robot_config.get("kinematics", {})
        kin = SO101Kinematics(
            r0=float(kin_cfg.get("r0", 0.0388)),
            z0=float(kin_cfg.get("z0", 0.1160)),
            l1=float(kin_cfg.get("l1", 0.1160)),
            l2=float(kin_cfg.get("l2", 0.1349)),
            l3=float(kin_cfg.get("l3", 0.1550)),
            pan_sign=float(kin_cfg.get("pan_sign", -1.0)),
        )
        default_cal = Path(__file__).resolve().parents[4] / "config/so101.calibration.json"
        cal_path = self.robot_config.get("calibration_file") or (default_cal if default_cal.is_file() else None)
        self.host = SO101Host(
            self.bridge,
            self._instruction,
            allow_motion=self.allow_motion,
            step_limit=self._step_limit,
            kinematics=kin,
            min_z_m=float(self.robot_config.get("min_z_m", 0.015)),
            gripper_max_opening=float(self.robot_config.get("gripper_max_opening", 0.65)),
            default_speed_rad_s=float(self.robot_config.get("default_speed_rad_s", 0.45)),
            max_image_width=int(self.robot_config.get("max_image_width", 640)),
            ready_xyz=self.robot_config.get("ready_xyz", [0.20, 0.0, 0.10]),
            ready_pitch_deg=float(self.robot_config.get("ready_pitch_deg", -75.0)),
            calibration_path=cal_path,
            policy_config=self.robot_config.get("policy"),
            vla_only=bool(self.robot_config.get("vla_only", False)),
            zones=self.robot_config.get("zones"),
            auto_attach_after_policy=bool(self.robot_config.get("auto_attach_after_policy", True)),
            check_bread=lambda image, position: self._check_bread(settings, image, position),
            check_table_cleared=lambda overhead, wrist=None, stop_event=None: self._check_table_cleared(
                settings, overhead, wrist, stop_event=stop_event
            ),
            check_side_jaw=lambda side_img: self._check_side_jaw(settings, side_img),
            check_grasp_held=lambda imgs: self._check_grasp_held(settings, imgs),
            stop_requested=lambda: self.over,
            attach=attach,
            log=rec.event,
            record_state=rec.state,
        )

    def close(self) -> None:
        if self.bridge is not None and self.rec is not None:
            self.rec.write_json(
                "controller-audit.json",
                {
                    "read_only": not self.allow_motion,
                    "write_calls": self.bridge.write_calls,
                },
            )

    def conclude(self, timeout_s: float) -> dict | None:
        return self.verdict

    @property
    def step(self) -> int:
        return 0 if self.host is None else self.host.step

    @property
    def step_limit(self) -> int:
        return self._step_limit

    @property
    def instruction(self) -> str:
        return self._instruction

    @property
    def over(self) -> bool:
        return self.host is not None and self.host.over

    @property
    def verdict(self) -> dict:
        return {"success": None, "step": self.step, "step_limit": self.step_limit}

    def dispatch(self, name: str, args: tuple, kwargs: dict):
        return self.host.dispatch(name, args, kwargs)

    def card(self, settings) -> tuple[str, dict]:
        if self.host.vla_only:
            mode_note = (
                "Control mode: VLA-only. Use robot.run_policy(...) for grasping/placement; "
                "each run_policy() automatically returns an updated tiled camera image for verification."
            )
        elif not self.host.policy_enabled:
            mode_note = (
                "Control mode: No-VLA (pure VLM + calibrated IK/visual servoing). "
                "robot.run_policy() is disabled; use robot.detect_objects(), robot.to_world(), "
                "robot.goto(), robot.move_joints(), robot.gripper(), robot.ready(), and robot.home()."
            )
        else:
            mode_note = "Use robot.run_policy(...) for trained VLA tasks, or robot.look() + calibrated moves when needed."
        initial_objs_block = ""
        if not self.host.vla_only and not self.host.policy_enabled and self.host.calibration is not None:
            try:
                initial_objs = self.host.detect_objects(attach_image=False)
                initial_objs_block = (
                    "## Initial Detected Objects (Unobstructed Overhead View — use these exact xyz!)\n"
                    f"{json.dumps(initial_objs, indent=2)}\n\n"
                )
            except Exception:
                pass
        cam_note = (
            "Initial images attached: overhead (camera1) and side (camera4) (wrist camera is ignored in No-VLA mode)."
            if not self.host.policy_enabled
            else "Initial images attached: overhead (camera1), wrist (camera3), side (camera4)."
        )
        text = (
            "# SO-101 Real-Robot Task\n\n"
            f"Instruction: {self._instruction}\n\n"
            "## Robot & Cameras\n"
            f"{json.dumps(self.host.task(), indent=2)}\n\n"
            "## Initial State\n"
            f"{json.dumps(self.host.state(), indent=2)}\n\n"
            f"{initial_objs_block}"
            f"{cam_note}\n"
            f"{mode_note}"
        )
        return text, {"task": self.info["task_name"], "read_only": not self.allow_motion}

    def start_pictures(self):
        imgs = self.host._last_images
        cams = ["overhead", "side"] if not self.host.policy_enabled else list(CANONICAL_CAMS)
        ordered = [c for c in cams if c in imgs]
        if self.host.vla_only and len(ordered) > 1:
            rendered = []
            for cname in ordered:
                src = self.host.annotate_zones(imgs[cname]) if cname == "overhead" else imgs[cname]
                im, _ = overlay.render(src, cam=cname, grid=False)
                rendered.append(im)
            return [("overhead+wrist+side", overlay.side_by_side(rendered))]
        return [
            (cam, self.host.annotate_zones(imgs[cam]) if cam == "overhead" else imgs[cam])
            for cam in ordered
        ]

    def frames(self):
        if self.host is None:
            return {}
        return dict(self.host._last_images)

    def tools(self):
        tools = copy.deepcopy(super().tools())
        finish = next(t["function"] for t in tools if t["function"]["name"] == "finish")
        if "done" not in finish["parameters"]["properties"]["status"]["enum"]:
            finish["parameters"]["properties"]["status"]["enum"].append("done")
        finish["description"] = "End the session and report observed results; no automatic physical success judge."
        return tools

    def report(self, finish) -> dict:
        return {
            "agent_report": finish,
            "success": None,
            "evaluation": {"source": "none"},
            "read_only": not self.allow_motion,
            "write_calls": 0 if self.bridge is None else self.bridge.write_calls,
        }

    def over_text(self) -> str:
        return "Session action budget exhausted; no automatic result evaluation."

    def timing_note(self) -> str:
        return "The real world does not pause. Read-only sessions never command arm or gripper motion."

    def finished_text(self) -> str:
        return "Session finished. The Orin bridge keeps holding the current pose until you stop it."


def main(argv=None) -> int:
    from ...runtime.episode import Episode, Settings

    root = Path(__file__).resolve().parents[4]
    ap = argparse.ArgumentParser(description="SO-101 real-robot backend (read-only by default)")
    ap.add_argument("--robot-config", type=Path, default=root / "config/so101.example.json")
    ap.add_argument("--config", type=Path, default=root / "config/so101.gpt62.json")
    ap.add_argument("--task", default="Inspect all three cameras and report what objects are on the table.")
    ap.add_argument("--name", default="inspect")
    ap.add_argument("--script", type=Path, help="Optional scripted cells (no model call)")
    ap.add_argument("--check", action="store_true", help="Run read-only connectivity & camera smoke check")
    ap.add_argument("--results", type=Path, default=root / "results")
    ap.add_argument("--step-limit", type=int, default=120)
    ap.add_argument(
        "--no-vla",
        action="store_true",
        help="Disable VLA policy (pi0.5) and control SO-101 purely via VLM + calibrated IK/visual servoing",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--read-only", action="store_true", help="Explicit default; refuses all motion")
    mode.add_argument("--allow-motion", action="store_true", help="Allow sending motion commands to Orin bridge")
    args = ap.parse_args(argv)

    if args.check and (args.allow_motion or args.script):
        ap.error("--check cannot be combined with --allow-motion or --script")

    robot_config = json.loads(args.robot_config.read_text())
    if args.no_vla:
        robot_config["vla_only"] = False
        policy_cfg = dict(robot_config.get("policy") or {})
        policy_cfg["enabled"] = False
        robot_config["policy"] = policy_cfg
    config = json.loads(args.config.read_text()) if args.config and args.config.exists() else {}
    if args.check:
        config["script"] = str(root / "scripts/so101_readonly.py")
    elif args.script:
        config["script"] = str(args.script.resolve())
    settings = Settings.from_config(config)
    if args.check:
        settings.script = str(root / "scripts/so101_readonly.py")

    session = SO101Session(
        robot_config,
        args.task,
        name=args.name,
        allow_motion=args.allow_motion,
        step_limit=args.step_limit,
    )
    episode = Episode(session, settings, args.results)
    episode.run()
    print(episode.rec.dir)
    failed_cell = False
    cells = episode.rec.dir / "cells.jsonl"
    if cells.exists():
        failed_cell = any(json.loads(line).get("error") for line in cells.read_text().splitlines())
    return int(episode.end in ("error", "gateway_error") or bool(failed_cell))
