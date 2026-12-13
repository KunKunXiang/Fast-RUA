"""SO-101 motion: goto / move_joints / gripper / ready / home / wait with safety floors and grasp checks."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from ...errors import Refused
from ...vision import overlay

GRIP_WORDS = {"open": 1.0, "close": 0.08, "closed": 0.08}


class MotionMixin:
    """Needs on self: bridge, kin, allow_motion, step, min_z_m, policy_enabled, gripper_max_opening,
    default_speed_rad_s, ready_xyz, ready_pitch_deg, check_side_jaw, check_grasp_held, refresh, attach, log,
    _needs_grasp_verify, _last_grasp_status, _last_state."""

    def _require_motion(self, dry_run: bool) -> None:
        if not dry_run and not self.allow_motion:
            raise Refused("Read-only session: pass --allow-motion (and arm bridge) to move the robot")


    def _verify_side_jaw_clearance(self, *, action: str) -> None:
        if self.policy_enabled or self.check_side_jaw is None:
            return
        self.log({"kind": "so101_side_jaw_check_start", "action": action})
        status = "unknown"
        side_img = None
        try:
            side_img = self.refresh(["side"]).get("side")
            if side_img is not None and side_img.size:
                status = str(self.check_side_jaw(side_img) or "unknown").strip().lower()
        except Exception as exc:
            self.log({"kind": "so101_side_jaw_check_error", "action": action, "error": str(exc)})
            return
        self.log({"kind": "so101_side_jaw_check", "action": action, "status": status})
        if status == "inner_jaw_on_bread":
            if side_img is not None and side_img.size:
                im, _ = overlay.render(side_img, cam="side", grid=False)
                self.attach("look", im, "Side-view check BLOCKED: inner/arm-side (left) jaw is over the bread")
            raise Refused(
                f"Side-view (camera4) check BLOCKED {action}: the inner/arm-side jaw (left jaw in side view) "
                "is over/on top of the bread! Lift up to z >= 0.045 m if low, pull back toward the arm base "
                "with robot.goto(by=[-0.025, 0, 0]), and verify in side camera that BOTH open jaws are outside the bread."
            )
        if status == "outer_jaw_on_bread":
            if side_img is not None and side_img.size:
                im, _ = overlay.render(side_img, cam="side", grid=False)
                self.attach("look", im, "Side-view check BLOCKED: outer/far (right) jaw is over the bread")
            raise Refused(
                f"Side-view (camera4) check BLOCKED {action}: the outer/far jaw (right jaw in side view) "
                "is over/on top of the bread! Lift up to z >= 0.045 m if low, shift forward away from the arm base "
                "with robot.goto(by=[+0.025, 0, 0]), and verify in side camera that BOTH open jaws are outside the bread."
            )

    def goto(
        self,
        xyz: list[float] | None = None,
        *,
        by: list[float] | None = None,
        pitch_deg: float | None = None,
        roll_deg: float | None = None,
        speed: float | None = None,
        dry_run: bool = False,
    ) -> dict:
        if (xyz is None) == (by is None):
            raise ValueError("Specify exactly one of xyz=[x,y,z] or by=[dx,dy,dz]")
        self._require_motion(dry_run)
        st = self.bridge.state()
        cur_q = np.asarray(st["joints_rad"], dtype=np.float64)
        cur_fk = self.kin.fk(cur_q)
        if xyz is not None:
            if len(xyz) != 3:
                raise ValueError("xyz must be [x, y, z] in metres")
            target_xyz = [float(v) for v in xyz]
        else:
            if len(by) != 3:
                raise ValueError("by must be [dx, dy, dz] in metres")
            target_xyz = [cur_fk["xyz"][i] + float(by[i]) for i in range(3)]

        if target_xyz[2] < self.min_z_m:
            raise ValueError(
                f"Target z={target_xyz[2]:.4f} m is below safety floor min_z_m={self.min_z_m:.4f} m"
            )
        # Block transporting to a tray if the latest post-lift grasp check reported EMPTY
        if (
            not dry_run
            and not self.policy_enabled
            and self._last_grasp_status == "empty"
            and abs(target_xyz[1]) >= 0.20
            and target_xyz[2] >= 0.08
        ):
            raise Refused(
                "2-view grasp check reported EMPTY gripper! Do NOT transport to the tray — "
                "call robot.gripper('open'), re-align over the bread, and re-grasp."
            )
        p_deg = float(cur_fk["pitch_deg"] if pitch_deg is None else pitch_deg)
        if pitch_deg is None:
            sol, p_deg = self.kin.ik_best_pitch(
                target_xyz,
                preferred_pitch_deg=p_deg,
                roll_deg=roll_deg,
                current_q=cur_q,
                bounds=st["bounds_rad"],
            )
        else:
            sol = self.kin.ik(
                target_xyz,
                pitch_deg=p_deg,
                roll_deg=roll_deg,
                current_q=cur_q,
                bounds=st["bounds_rad"],
            )
        spd = float(self.default_speed_rad_s if speed is None else speed)
        res = self.bridge.move_joints(sol.tolist(), speed_rad_s=spd, dry_run=dry_run)
        if not dry_run:
            self.step += 1
        final_fk = self.kin.fk(res.get("final_rad", res["target_rad"]))
        out = {
            "dry_run": bool(dry_run),
            "target_xyz": [round(v, 4) for v in target_xyz],
            "target_pitch_deg": round(p_deg, 2),
            "final_xyz": final_fk["xyz"],
            "final_pitch_deg": final_fk["pitch_deg"],
            "duration_s": res.get("duration_s", 0.0),
            "aborted": res.get("aborted", False),
            "abort_reason": res.get("abort_reason", ""),
        }
        # After closing low and lifting up in No-VLA mode, automatically run 3-view grasp check
        if (
            not dry_run
            and not self.policy_enabled
            and self._needs_grasp_verify
            and self.check_grasp_held is not None
            and final_fk["xyz"][2] >= 0.08
        ):
            self._needs_grasp_verify = False
            self.log({"kind": "so101_grasp_check_start"})
            try:
                imgs = self.refresh()
                g_status = str(self.check_grasp_held(imgs) or "unknown").strip().lower()
            except Exception as exc:
                self.log({"kind": "so101_grasp_check_error", "error": str(exc)})
                g_status = "unknown"
            self._last_grasp_status = g_status
            self.log({"kind": "so101_grasp_check", "status": g_status})
            out["grasp_verified"] = g_status
        self.log({"kind": "so101_goto", **out})
        return out

    def move_joints(
        self,
        target: list[float] | None = None,
        *,
        by: list[float] | None = None,
        speed: float | None = None,
        dry_run: bool = False,
    ) -> dict:
        if (target is None) == (by is None):
            raise ValueError("Specify exactly one of target=[...] or by=[...]")
        self._require_motion(dry_run)
        st = self.bridge.state()
        cur_q = np.asarray(st["joints_rad"], dtype=np.float64)
        if target is not None:
            if len(target) not in (5, 6):
                raise ValueError("target must have 5 or 6 joint angles in radians (use None to keep a joint unchanged)")
            vals = [float(cur_q[i]) if v is None else float(v) for i, v in enumerate(target)]
            if len(vals) == 5:
                vals.append(float(cur_q[5]))
            goal = np.asarray(vals, dtype=np.float64)
        else:
            if len(by) not in (5, 6):
                raise ValueError("by must have 5 or 6 joint deltas in radians")
            vals = [0.0 if v is None else float(v) for v in by]
            if len(vals) == 5:
                vals.append(0.0)
            goal = cur_q + np.asarray(vals, dtype=np.float64)
        spd = float(self.default_speed_rad_s if speed is None else speed)
        res = self.bridge.move_joints(goal.tolist(), speed_rad_s=spd, dry_run=dry_run)
        if not dry_run:
            self.step += 1
        final_fk = self.kin.fk(res.get("final_rad", res["target_rad"]))
        out = {
            "dry_run": bool(dry_run),
            "target_rad": [round(v, 4) for v in res["target_rad"]],
            "final_rad": [round(v, 4) for v in res.get("final_rad", res["target_rad"])],
            "final_xyz": final_fk["xyz"],
            "duration_s": res.get("duration_s", 0.0),
            "aborted": res.get("aborted", False),
            "abort_reason": res.get("abort_reason", ""),
        }
        self.log({"kind": "so101_move_joints", **out})
        return out

    def gripper(self, opening: str | float, *, dry_run: bool = False) -> dict:
        if isinstance(opening, str):
            key = opening.strip().lower()
            if key not in GRIP_WORDS:
                raise ValueError("gripper expects 'open', 'close', or a float in [0, 1]")
            val = GRIP_WORDS[key]
        else:
            val = float(opening)
            if not 0.0 <= val <= 1.0:
                raise ValueError("gripper opening must be in [0.0, 1.0]")
        self._require_motion(dry_run)
        scaled = val * self.gripper_max_opening
        st_before = self.bridge.state()
        cur_opening = float(st_before.get("gripper_opening", 0.0))
        closing = scaled < cur_opening - 0.01
        # Track low closes so the subsequent lift runs the 2-view grasp confirmation check
        cur_z = self.kin.fk(st_before["joints_rad"])["xyz"][2]
        if not dry_run:
            if closing and cur_z < 0.045:
                self._needs_grasp_verify = True
                self._last_grasp_status = None
            elif not closing:
                self._needs_grasp_verify = False
                self._last_grasp_status = None
        # Close gently (slower speed) to avoid slamming into soft objects or overloading the servo
        spd = 0.45 if closing else 0.65
        res = self.bridge.gripper(scaled, speed_rad_s=spd, dry_run=dry_run)
        actual_opening = None
        stalled_on_object = False
        load_relieved = False
        hold_opening = scaled
        gripper_load = None
        if not dry_run:
            self.step += 1
            try:
                st_after = self.bridge.state()
                self._last_state = st_after
                actual_opening = round(float(st_after.get("gripper_opening", scaled)), 3)
                if st_after.get("gripper_load") is not None:
                    gripper_load = st_after.get("gripper_load")
                elif isinstance(st_after.get("loads"), list) and len(st_after["loads"]) >= 6:
                    gripper_load = st_after["loads"][5]
                elif isinstance(st_after.get("efforts"), list) and len(st_after["efforts"]) >= 6:
                    gripper_load = st_after["efforts"][5]
                # Active stall-relief: if jaws stopped against an object (actual > commanded),
                # immediately back off the target to just ~0.4% below actual contact width so
                # the STS3215 gripper servo holds gently without squishing or high stall torque.
                stall_gap = actual_opening - scaled
                if closing and stall_gap > 0.015:
                    stalled_on_object = True
                    hold_opening = round(max(scaled, actual_opening - 0.004), 3)
                    self.bridge.gripper(hold_opening, speed_rad_s=0.35, dry_run=False)
                    load_relieved = True
            except Exception:
                pass
        out: dict[str, Any] = {
            "dry_run": bool(dry_run),
            "opening": val,
            "commanded_scaled": round(scaled, 3),
            "actual_opening": actual_opening,
            "hold_opening": round(hold_opening, 3),
            "stalled_on_object": stalled_on_object,
            "load_relieved": load_relieved,
            "duration_s": res.get("duration_s", 0.0),
            "aborted": res.get("aborted", False),
        }
        if gripper_load is not None:
            out["gripper_load"] = gripper_load
        self.log({"kind": "so101_gripper", **out})
        return out

    def ready(self, *, dry_run: bool = False) -> dict:
        return self.goto(self.ready_xyz, pitch_deg=self.ready_pitch_deg, speed=0.40, dry_run=dry_run)

    def home(self, *, dry_run: bool = False) -> dict:
        self._require_motion(dry_run)
        res = self.bridge.home(dry_run=dry_run)
        if not dry_run:
            self.step += 1
        self.log({"kind": "so101_home", "dry_run": dry_run})
        return {
            "dry_run": bool(dry_run),
            "duration_s": res.get("duration_s", 0.0),
            "aborted": res.get("aborted", False),
        }

    def wait(self, seconds: float = 0.5) -> dict:
        sec = float(np.clip(float(seconds), 0.05, 5.0))
        time.sleep(sec)
        return {"waited_s": sec}
