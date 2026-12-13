"""SO-101 VLA policy execution (pi0.5 on the Orin bridge) and the collect-all early-stop monitor."""
from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from ...errors import Refused
from ...kernel.host import Stop
from ...vision import overlay
from .client import BridgeError
from .vision import CANONICAL_CAMS

COLLECT_ALL_BREAD_TASK = "place all the bread on the table into the plate on the right"
BREAD_START_POSITION = {
    **{f"pick up the {position} bread and place it into the plate": position
       for position in ("left", "middle", "right")},
    COLLECT_ALL_BREAD_TASK: "left",
}


class PolicyMixin:
    """Needs on self: bridge, kin, policy_config, check_bread, check_table_cleared, stop_requested,
    auto_attach_after_policy, max_image_width, step, refresh, annotate_zones, attach, log, _require_motion."""

    def _start_collect_all_monitor(
        self, task_str: str, cfg: dict[str, Any]
    ) -> tuple[threading.Event, list[str], threading.Thread]:
        """Monitor an open-ended collect-all policy and stop early once visually cleared."""
        done_event = threading.Event()
        triggered_reason: list[str] = []
        poll_s = max(0.2, float(cfg.get("early_stop_poll_s", 1.0)))
        min_elapsed_s = max(0.0, float(cfg.get("early_stop_min_elapsed_s", 12.0)))
        idle_s = max(0.5, float(cfg.get("early_stop_idle_s", 3.0)))
        check_interval_s = max(1.0, float(cfg.get("early_stop_check_interval_s", 6.0)))
        moving_check_interval_s = max(check_interval_s, float(cfg.get("early_stop_moving_check_interval_s", 15.0)))
        still_tol_rad = max(0.005, float(cfg.get("early_stop_still_tol_rad", 0.06)))
        resume_tol_rad = max(still_tol_rad * 1.5, 0.09)

        def _max_joint_delta(a: list[float] | None, b: list[float] | None) -> float | None:
            if not a or not b or len(a) != len(b):
                return None
            return max(abs(float(x) - float(y)) for x, y in zip(a, b))

        def _loop() -> None:
            t_start = time.monotonic()
            prev_joints: list[float] | None = None
            still_since: float | None = None
            last_check_t = -moving_check_interval_s
            consecutive_cleared = 0

            while not done_event.wait(poll_s):
                if self.stop_requested():
                    return
                try:
                    health = self.bridge.health()
                except Exception:
                    continue
                prog = health.get("policy_progress")
                if not isinstance(prog, dict):
                    still_since = None
                    prev_joints = None
                    consecutive_cleared = 0
                    continue
                phase = str(prog.get("phase") or "").upper()
                if phase == "RETURNING_HOME":
                    return
                joints = health.get("joints_rad")
                delta = _max_joint_delta(joints, prev_joints)
                is_still = delta is not None and delta <= still_tol_rad
                prev_joints = list(joints) if joints else None

                now = time.monotonic()
                if is_still:
                    if still_since is None:
                        still_since = now
                else:
                    still_since = None

                elapsed = now - t_start
                if elapsed < min_elapsed_s:
                    continue
                is_idle_ready = still_since is not None and (now - still_since) >= idle_s
                required_interval = check_interval_s if is_idle_ready else moving_check_interval_s
                if (now - last_check_t) < required_interval:
                    continue

                last_check_t = now
                joints_before = list(joints) if joints else None
                self.log({
                    "kind": "so101_policy_check_start",
                    "task": task_str,
                    "elapsed_s": round(elapsed, 1),
                    "phase": phase,
                    "still": is_idle_ready,
                })
                try:
                    raw_imgs, _ = self.bridge.images(["camera1", "camera3"], max_width=self.max_image_width)
                except Exception as exc:
                    self.log({"kind": "so101_policy_check_error", "error": str(exc)})
                    continue
                overhead = raw_imgs.get("camera1")
                wrist = raw_imgs.get("camera3")
                if overhead is None or not getattr(overhead, "size", 0):
                    consecutive_cleared = 0
                    self.log({"kind": "so101_policy_check", "task": task_str, "status": "unknown", "elapsed_s": round(time.monotonic() - t_start, 1)})
                    continue

                check_overhead = self.annotate_zones(overhead)
                try:
                    status = self.check_table_cleared(check_overhead, wrist, stop_event=done_event)
                except Exception as exc:
                    self.log({"kind": "so101_policy_check_error", "error": str(exc)})
                    continue
                self.log({
                    "kind": "so101_policy_check",
                    "task": task_str,
                    "status": status,
                    "elapsed_s": round(time.monotonic() - t_start, 1),
                })
                if status != "cleared":
                    consecutive_cleared = 0
                    continue
                consecutive_cleared += 1
                if done_event.is_set() or self.stop_requested():
                    continue

                # Re-verify policy state & motion after VLM call before stopping
                try:
                    health_now = self.bridge.health()
                except Exception:
                    continue
                prog_now = health_now.get("policy_progress")
                if not isinstance(prog_now, dict):
                    return
                phase_now = str(prog_now.get("phase") or "").upper()
                if phase_now == "RETURNING_HOME":
                    return
                move_delta = _max_joint_delta(health_now.get("joints_rad"), joints_before)
                moved_during_check = move_delta is not None and move_delta > resume_tol_rad
                if (not is_idle_ready or moved_during_check) and consecutive_cleared < 2:
                    self.log({
                        "kind": "so101_policy_check_skipped",
                        "task": task_str,
                        "reason": "robot_in_motion_need_reconfirm",
                        "phase": phase_now,
                        "move_delta_rad": None if move_delta is None else round(move_delta, 4),
                    })
                    still_since = None
                    continue

                triggered_reason.append("table_cleared")
                self.log({
                    "kind": "so101_policy_early_stop",
                    "task": task_str,
                    "reason": "table_cleared",
                    "elapsed_s": round(time.monotonic() - t_start, 1),
                })
                try:
                    self.bridge.stop(estop=False)
                except Exception as exc:
                    self.log({"kind": "so101_policy_check_error", "error": str(exc)})
                return

        thread = threading.Thread(target=_loop, name="so101-policy-monitor", daemon=True)
        thread.start()
        return done_event, triggered_reason, thread

    def run_policy(
        self,
        task: str,
        *,
        stop_after_cycles: int | None = 1,
        max_duration_s: float = 60.0,
        return_home: bool = True,
        dry_run: bool = False,
    ) -> dict:
        task_str = str(task).strip()
        if not task_str:
            raise ValueError("task must be a non-empty string")
        self._require_motion(dry_run)
        task_key = " ".join(task_str.lower().split()).rstrip(".!。")
        position = BREAD_START_POSITION.get(task_key)
        if not dry_run and position is None and ("bread" in task_key or "面包" in task_key):
            raise Refused("Use an exact trained bread policy instruction so the pickup position can be checked")
        if position and not dry_run:
            self.log({"kind": "so101_bread_check_start", "task": task_str, "position": position})
            status = "unknown"
            try:
                image = self.refresh(["overhead"]).get("overhead")
                if image is not None and image.size and self.check_bread is not None:
                    check_img = self.annotate_zones(image, highlight=position)
                    status = self.check_bread(check_img, position)
            except BridgeError as exc:
                self.log({"kind": "so101_bread_check_error", "error": str(exc)})
            self.log({"kind": "so101_bread_check", "position": position, "status": status})
            if status != "present":
                reason = "no bread seen" if status == "absent" else "bread presence could not be confirmed"
                raise Refused(f"Bread policy blocked at the {position} position: {reason}")
        if self.stop_requested():
            raise Stop("Stopped before starting the policy")
        cfg = self.policy_config
        cycles = None if (stop_after_cycles is None or int(stop_after_cycles) <= 0) else int(stop_after_cycles)
        dur = float(np.clip(float(max_duration_s), 1.0, 120.0))
        self.log({"kind": "so101_run_policy_start", "task": task_str, "max_duration_s": dur})
        monitor_done: threading.Event | None = None
        early_stop_reasons: list[str] = []
        monitor_thread: threading.Thread | None = None
        if (
            not dry_run
            and cycles is None
            and task_key == COLLECT_ALL_BREAD_TASK
            and self.check_table_cleared is not None
            and bool(cfg.get("early_stop_enabled", True))
        ):
            monitor_done, early_stop_reasons, monitor_thread = self._start_collect_all_monitor(task_str, cfg)
        try:
            res = self.bridge.run_policy(
                task_str,
                policy_host=str(cfg.get("host", "192.168.1.66")),
                policy_port=int(cfg.get("port", 8010)),
                max_duration_s=dur,
                stop_after_cycles=cycles,
                return_home=bool(return_home),
                max_velocity=float(cfg.get("max_velocity", 0.8)),
                max_step=float(cfg.get("max_step", 0.08)),
                max_accel=float(cfg.get("max_accel", 4.0)),
                blend_steps=int(cfg.get("blend_steps", 3)),
                hz=float(cfg.get("hz", 30.0)),
                command_hz=float(cfg.get("command_hz", 60.0)),
                infer_lead_steps=int(cfg.get("infer_lead_steps", 3)),
                smooth_passes=int(cfg.get("smooth_passes", 0)),
                use_rtc=cfg.get("use_rtc", None),
                dry_run=bool(dry_run),
                cycle_config=cfg.get("cycle_config", None),
            )
        finally:
            if monitor_done is not None:
                monitor_done.set()
            if monitor_thread is not None:
                monitor_thread.join(timeout=2.0)

        stop_reason = res.get("stop_reason", "")
        returned_home = bool(res.get("returned_home", False))
        return_home_error = res.get("return_home_error")
        if early_stop_reasons and not self.stop_requested():
            if stop_reason in ("aborted", ""):
                stop_reason = early_stop_reasons[0]
            if return_home and not returned_home:
                try:
                    home_res = self.bridge.home(dry_run=False)
                    returned_home = not bool(home_res.get("aborted", False))
                except BridgeError as exc:
                    return_home_error = str(exc)

        if not dry_run:
            self.step += 1
        out: dict[str, Any] = {
            "dry_run": bool(dry_run),
            "task": task_str,
            "stop_reason": stop_reason,
            "cycles_completed": int(res.get("cycles_completed", 0)),
            "cycle_phase": res.get("cycle_phase", ""),
            "steps": int(res.get("steps", 0)),
            "duration_s": res.get("duration_s", 0.0),
            "returned_home": returned_home,
        }
        if dry_run:
            out["initial_infer_ms"] = res.get("initial_infer_ms")
            out["action_shape"] = res.get("action_shape")
        else:
            try:
                imgs = self.refresh()
                fk = self.kin.fk(self._last_state["joints_rad"])
                out["final_xyz"] = fk["xyz"]
                if self.auto_attach_after_policy and imgs:
                    ordered = [c for c in CANONICAL_CAMS if c in imgs]
                    rendered = []
                    for cname in ordered:
                        src = self.annotate_zones(imgs[cname]) if cname == "overhead" else imgs[cname]
                        im, _ = overlay.render(src, cam=cname, grid=False)
                        rendered.append(im)
                    if len(rendered) > 1:
                        self.attach("look", overlay.side_by_side(rendered), f"After run_policy ({task_str})")
                    elif rendered:
                        self.attach("look", rendered[0], f"After run_policy ({task_str})")
                    out["attached_image"] = True
            except Exception:
                pass
        if res.get("cycle_events"):
            out["cycle_events"] = res["cycle_events"]
        if return_home_error:
            out["return_home_error"] = return_home_error
        self.log({"kind": "so101_run_policy", **out})
        return out
