"""Standalone Web Chat UI for Fast-RUA SO-101 (Plan A, zero extra dependencies).

Launch:
  OPENAI_API_KEY=dummy PYTHONPATH=harness/src ~/.local/share/so101-rua-venv/bin/python \
    -m rua_harness.real.so101.web_ui --port 18520
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from ...kernel.host import Stop
from ...runtime import llm as llm_mod
from ...runtime.card import PROMPTS, system_prompt
from ...runtime.episode import Episode, Settings
from .client import BridgeError, SO101BridgeClient
from .host import CAM_TO_BRIDGE
from .kinematics import SO101Kinematics
from .session import SO101Session


def _list_so101_prompt_variants() -> list[dict[str, str]]:
    folder = PROMPTS / "so101"
    known_labels = {
        "default": "默认提示词 (VLA + IK · 01-world.md)",
        "no_vla": "通用无 VLA (纯大模型 IK · 01-world.no_vla.md)",
        "bread_calibrated": "抓面包→左盘① · 标定检测 + 腕部精调 (纯运动控制)",
        "bread_visual_servo": "抓面包→左盘② · 纯视觉伺服 (免标定，纯运动控制)",
        "bread_two_view": "抓面包→左盘③ · 双目三角测量 3D 精抓 (纯运动控制)",
    }
    variants: list[dict[str, str]] = []
    if (folder / "01-world.md").is_file():
        variants.append({"id": "default", "label": known_labels["default"], "file": "01-world.md"})
    for path in sorted(folder.glob("01-world.*.md")):
        vid = path.stem.split(".", 1)[1]
        if not vid or vid == "default":
            continue
        variants.append({
            "id": vid,
            "label": known_labels.get(vid, f"自定义 ({vid} · {path.name})"),
            "file": path.name,
        })
    return variants


def _encode_rgb_jpeg_b64(rgb: np.ndarray, max_width: int = 1280, quality: int = 90) -> str:
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if im.width > max_width:
        h = max(1, int(round(im.height * (max_width / float(im.width)))))
        im = im.resize((max_width, h), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class StreamingSO101Session(SO101Session):
    """Wraps SO101Session to stream live reply/cell/image/finish events to the Web UI."""

    def __init__(
        self,
        robot_config: dict,
        instruction: str,
        *,
        emit,
        set_live,
        stop_event: threading.Event,
        **kwargs,
    ):
        super().__init__(robot_config, instruction, **kwargs)
        self._emit = emit
        self._set_live = set_live
        self._stop_event = stop_event
        self._model_live = {}

    @property
    def over(self) -> bool:
        return self._stop_event.is_set() or super().over

    def dispatch(self, name: str, args: tuple, kwargs: dict):
        if self._stop_event.is_set():
            raise Stop("Stopped by operator in Web UI")
        if name == "run_policy":
            try:
                return super().dispatch(name, args, kwargs)
            finally:
                self._set_live(None)
        return super().dispatch(name, args, kwargs)

    def open(self, settings, rec, attach) -> None:
        orig_event = rec.event
        orig_cell = rec.cell

        def wrapped_event(ev: dict):
            kind = ev.get("kind")
            if kind == "request_prompt":
                self._emit({
                    "type": "prompt",
                    "turn": ev.get("turn"),
                    "messages": ev.get("messages") or [],
                    "images": ev.get("images", 0),
                })
                return
            if kind == "request_reasoning_delta":
                self._model_live["reasoning"] = self._model_live.get("reasoning", "") + ev["text"]
                self._set_live(self._model_live)
                return
            if kind == "request_text_delta":
                self._model_live["text"] = self._model_live.get("text", "") + ev["text"]
                self._set_live(self._model_live)
                return
            if kind == "request_call_start":
                calls = list(self._model_live.get("calls") or [])
                if ev.get("name") and ev["name"] not in calls:
                    calls.append(ev["name"])
                self._model_live["calls"] = calls
                self._set_live(self._model_live)
                return
            if kind == "request_call_delta":
                self._model_live["code"] = self._model_live.get("code", "") + ev["text"]
                self._set_live(self._model_live)
                return
            orig_event(ev)
            if kind == "so101_bread_check_start":
                self._set_live({"phase": "bread_check", "position": ev["position"], "_t0": time.monotonic()})
            elif kind == "so101_bread_check" and ev["status"] != "present":
                positions = {"left": "左侧", "middle": "中间", "right": "右侧"}
                position = positions[ev["position"]]
                reason = "未看到面包" if ev["status"] == "absent" else "无法确认有面包"
                self._emit({"type": "system", "text": f"策略未启动 · {position}{reason}"})
            elif kind == "so101_side_jaw_check_start":
                self._set_live({"phase": "side_jaw_check", "action": ev.get("action", ""), "_t0": time.monotonic()})
            elif kind == "so101_side_jaw_check" and ev["status"] in ("inner_jaw_on_bread", "outer_jaw_on_bread"):
                which = "靠内机械臂夹爪（侧视左侧）" if ev["status"] == "inner_jaw_on_bread" else "靠外夹爪（侧视右侧）"
                self._emit({"type": "system", "text": f"侧视安全拦截 · {which}正压在面包上方，已阻止下探/闭合，要求先回撤对齐"})
            elif kind == "so101_grasp_check_start":
                self._set_live({"phase": "grasp_check", "_t0": time.monotonic()})
            elif kind == "so101_grasp_check":
                st = ev.get("status", "unknown")
                if st == "held":
                    self._emit({"type": "system", "text": "三视角抓持确认 · 已抓住面包，可移往目标盘子"})
                elif st == "empty":
                    self._emit({"type": "system", "text": "三视角抓持确认 · 未抓住（夹爪为空），已禁止空抓搬运"})
            elif kind == "so101_run_policy_start":
                self._set_live({**ev, "phase": "policy", "_t0": time.monotonic()})
            elif kind == "so101_policy_early_stop":
                self._emit({"type": "system", "text": "视觉确认桌面已清空 · 提前结束策略并回安全位"})
            elif kind == "request_start":
                self._model_live = {"phase": "model", "stage": "connecting", "attempt": ev["attempt"],
                                    "_t0": time.monotonic()}
                self._set_live(self._model_live)
            elif kind == "request_stream":
                self._model_live.update(ev)
                self._set_live(self._model_live)
            elif kind == "request_retry":
                self._model_live.update(ev, stage="retry", _t0=time.monotonic())
                self._set_live(self._model_live)
            elif kind == "request":
                self._emit({"type": "request", "detail": ev})
            elif kind == "reply":
                self._emit({
                    "type": "reply",
                    "turn": ev.get("turn"),
                    "text": ev.get("text") or "",
                    "reasoning": ev.get("reasoning") or "",
                    "calls": ev.get("calls") or [],
                    "call_details": ev.get("call_details") or [],
                    "usage": ev.get("usage") or {},
                    "seconds": ev.get("seconds"),
                })
            elif kind == "finish":
                self._emit({
                    "type": "finish",
                    "status": ev.get("status", "done"),
                    "summary": ev.get("summary", ""),
                })
            elif kind in ("so101_goto", "so101_move_joints", "so101_gripper", "so101_home", "so101_run_policy"):
                self._emit({"type": "action", "action": kind, "detail": ev})
            elif kind == "error":
                self._emit({"type": "error", "message": ev.get("traceback") or str(ev)})

        def wrapped_cell(number, code, result, *args, **kwargs):
            orig_cell(number, code, result, *args, **kwargs)
            self._emit({
                "type": "cell",
                "number": number,
                "code": code,
                "output": result.get("output") or "",
                "error": result.get("error") or "",
            })

        def wrapped_attach(kind: str, image: np.ndarray, caption: str = ""):
            attach(kind, image, caption)
            try:
                self._emit({
                    "type": "image",
                    "caption": caption or kind,
                    "jpeg_b64": _encode_rgb_jpeg_b64(image),
                })
            except Exception:
                pass

        rec.event = wrapped_event
        rec.cell = wrapped_cell
        super().open(settings, rec, wrapped_attach)


class WebController:
    def __init__(self, robot_config: dict, model_config: dict, results_dir: Path, *, allow_motion_cap: bool):
        self.robot_config = dict(robot_config)
        self.model_config = dict(model_config)
        self.results_dir = Path(results_dir)
        self.allow_motion_cap = bool(allow_motion_cap)
        self.bridge = SO101BridgeClient(
            self.robot_config["bridge_url"],
            timeout_s=float(self.robot_config.get("timeout_s", 15.0)),
        )
        kin_cfg = self.robot_config.get("kinematics", {})
        self.kin = SO101Kinematics(
            r0=float(kin_cfg.get("r0", 0.0388)),
            z0=float(kin_cfg.get("z0", 0.1160)),
            l1=float(kin_cfg.get("l1", 0.1160)),
            l2=float(kin_cfg.get("l2", 0.1349)),
            l3=float(kin_cfg.get("l3", 0.1550)),
            pan_sign=float(kin_cfg.get("pan_sign", -1.0)),
        )
        policy_cfg = dict(self.robot_config.get("policy") or {})
        self.policy_configured = bool(policy_cfg.get("host") or policy_cfg.get("tasks"))
        self.policy_default_enabled = bool(policy_cfg) and bool(policy_cfg.get("enabled", True))
        self.policy_name = str(policy_cfg.get("name", "pi0.5"))
        if self.policy_default_enabled:
            self.default_control_mode = "vla_only" if bool(self.robot_config.get("vla_only", False)) else "hybrid"
        else:
            self.default_control_mode = "no_vla"
        self._lock = threading.Lock()
        self._events: list[dict] = []
        self._live: dict | None = None
        self._running = False
        self._current_task = ""
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._active_session: StreamingSO101Session | None = None
        self._active_episode: Episode | None = None

    def set_live(self, live: dict | None) -> None:
        with self._lock:
            self._live = None if live is None else dict(live)

    def emit(self, event: dict) -> None:
        with self._lock:
            if event.get("type") in ("reply", "done", "error"):
                self._live = None
            row = dict(event)
            row["id"] = len(self._events)
            row["ts"] = round(time.time(), 3)
            self._events.append(row)

    def get_events(self, since: int = 0) -> dict:
        with self._lock:
            live = None
            if self._live is not None:
                live = dict(self._live)
                live["elapsed_s"] = round(time.monotonic() - live.pop("_t0", time.monotonic()), 1)
            return {
                "events": self._events[max(0, since):],
                "next_id": len(self._events),
                "running": self._running,
                "current_task": self._current_task,
                "live": live,
            }

    def clear_events(self) -> dict:
        with self._lock:
            if self._running:
                raise RuntimeError("Cannot clear chat while a task is running")
            self._events.clear()
            return {"ok": True}

    def status(self) -> dict:
        with self._lock:
            running = self._running
            current_task = self._current_task
        out = {
            "bridge_url": self.robot_config["bridge_url"],
            "model": self.model_config.get("model", ""),
            "api_base": self.model_config.get("api_base", ""),
            "running": running,
            "current_task": current_task,
            "allow_motion_cap": self.allow_motion_cap,
            "policy_configured": self.policy_configured,
            "policy_default_enabled": self.policy_default_enabled,
            "default_control_mode": self.default_control_mode,
            "policy_name": self.policy_name,
            "prompt_variants": _list_so101_prompt_variants(),
            "bridge_ok": False,
        }
        try:
            h = self.bridge.health()
            joints = h["joints_rad"]
            fk = self.kin.fk(joints)
            home = h.get("home_pose")
            at_home = None
            if home is not None and len(home) >= 5 and len(joints) >= 5:
                at_home = all(abs(actual - target) <= 0.05 for actual, target in zip(joints[:5], home[:5]))
            out.update({
                "bridge_ok": True,
                "bridge_armed": bool(h.get("armed", False)),
                "bridge_allow_motion": bool(h.get("allow_motion", False)),
                "cameras_ready": h.get("cameras_ready", []),
                "joints_rad": [round(x, 4) for x in h["joints_rad"]],
                "gripper_opening": round(float(h.get("gripper_opening", 0.0)), 3),
                "xyz": fk["xyz"],
                "pitch_deg": fk["pitch_deg"],
                "yaw_deg": fk["yaw_deg"],
                "policy_progress": h.get("policy_progress"),
                "at_home": at_home,
            })
        except Exception as exc:
            out["bridge_error"] = str(exc)
        return out

    def get_frame(self, cam: str, max_width: int = 640) -> bytes:
        bcam = CAM_TO_BRIDGE.get(cam, cam)
        return self.bridge._request("GET", f"/image/{bcam}?max_width={int(max_width)}")

    def _resolve_strategy(
        self,
        *,
        control_mode: str | None = None,
        prompt_variant: str | None = None,
        use_vla: bool | None = None,
    ) -> tuple[str, str]:
        if control_mode is not None and str(control_mode).strip():
            mode = str(control_mode).strip().lower()
        elif use_vla is not None:
            mode = ("vla_only" if self.default_control_mode == "vla_only" else "hybrid") if use_vla else "no_vla"
        else:
            mode = self.default_control_mode
        if mode not in ("hybrid", "vla_only", "no_vla"):
            raise ValueError(f"Unknown control_mode {mode!r}; expected 'hybrid', 'vla_only', or 'no_vla'")
        if mode in ("hybrid", "vla_only") and not self.policy_configured:
            raise ValueError("VLA policy is not configured in the current robot config")

        available_ids = {v["id"] for v in _list_so101_prompt_variants()}
        raw_variant = "" if prompt_variant is None else str(prompt_variant).strip()
        if not raw_variant or raw_variant == "auto":
            variant = "no_vla" if mode == "no_vla" else "default"
        else:
            if raw_variant not in available_ids:
                raise ValueError(f"Unknown prompt_variant {raw_variant!r}; available: {sorted(available_ids)}")
            variant = raw_variant
        return mode, variant

    def get_prompt_preview(self, *, control_mode: str | None = None, prompt_variant: str | None = None) -> dict:
        mode = str(control_mode or self.default_control_mode).strip().lower()
        raw_variant = "" if prompt_variant is None else str(prompt_variant).strip()
        if not raw_variant or raw_variant == "auto":
            variant = "no_vla" if mode == "no_vla" else "default"
        else:
            variant = raw_variant
        text = system_prompt("so101", None if variant == "default" else variant)
        return {"control_mode": mode, "prompt_variant": variant, "text": text}

    def start_task(
        self,
        prompt: str,
        *,
        allow_motion: bool = False,
        use_vla: bool | None = None,
        control_mode: str | None = None,
        prompt_variant: str | None = None,
    ) -> dict:
        prompt = str(prompt).strip()
        if not prompt:
            raise ValueError("Task prompt cannot be empty")
        use_motion = bool(allow_motion)
        if use_motion and not self.allow_motion_cap:
            raise PermissionError("Web UI was started in read-only mode (restart with --allow-motion)")
        mode, variant = self._resolve_strategy(
            control_mode=control_mode,
            prompt_variant=prompt_variant,
            use_vla=use_vla,
        )
        effective_vla = mode != "no_vla"
        with self._lock:
            if self._running:
                raise RuntimeError("Another task is already running; stop it first")
            self._running = True
            self._current_task = prompt
            self._stop_event.clear()

        self.emit({
            "type": "user",
            "text": prompt,
            "allow_motion": use_motion,
            "use_vla": effective_vla,
            "control_mode": mode,
            "prompt_variant": variant,
        })
        self._worker = threading.Thread(
            target=self._run_episode,
            args=(prompt, use_motion, mode, variant),
            daemon=True,
        )
        self._worker.start()
        return {
            "ok": True,
            "allow_motion": use_motion,
            "use_vla": effective_vla,
            "control_mode": mode,
            "prompt_variant": variant,
        }

    def _run_episode(self, prompt: str, allow_motion: bool, control_mode: str, prompt_variant: str) -> None:
        orig_pieces = llm_mod.Gateway.pieces
        ctrl = self

        def _extract_partial_code(calls_dict: dict) -> str:
            for c in calls_dict.values():
                fn = c.get("function") or {}
                if fn.get("name") == "python":
                    raw = fn.get("arguments") or ""
                    if isinstance(raw, list):
                        raw = "".join(raw)
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict) and "code" in parsed:
                            return str(parsed["code"])
                    except Exception:
                        marker = '"code"'
                        idx = raw.find(marker)
                        if idx != -1:
                            colon = raw.find(":", idx + len(marker))
                            q = raw.find('"', colon + 1) if colon != -1 else -1
                            if q != -1:
                                frag = raw[q + 1 :]
                                if frag.endswith('"}'):
                                    frag = frag[:-2]
                                return frag.replace("\\n", "\n").replace('\\"', '"')
            return ""

        class _LivePieces(orig_pieces):
            def add(self, data: str):
                res = super().add(data)
                call_names = [c["function"]["name"] for c in self.calls.values() if c["function"].get("name")]
                session._model_live.update({
                    "reasoning": "".join(self.reasoning),
                    "text": "".join(self.text),
                    "code": _extract_partial_code(self.calls),
                    "calls": call_names,
                })
                ctrl.set_live(session._model_live)
                return res

        llm_mod.Gateway.pieces = _LivePieces
        try:
            os.environ.setdefault("OPENAI_API_KEY", "dummy")
            cfg = dict(self.model_config)
            cfg["stream"] = True
            settings = Settings.from_config(cfg)
            ep_robot_config = dict(self.robot_config)
            ep_policy = dict(ep_robot_config.get("policy") or {})
            ep_policy["enabled"] = control_mode != "no_vla"
            ep_robot_config["policy"] = ep_policy
            ep_robot_config["vla_only"] = control_mode == "vla_only"
            session = StreamingSO101Session(
                ep_robot_config,
                prompt,
                name="webchat",
                allow_motion=allow_motion,
                step_limit=120,
                prompt_variant=prompt_variant,
                emit=self.emit,
                set_live=self.set_live,
                stop_event=self._stop_event,
            )
            episode = Episode(session, settings, self.results_dir)
            with self._lock:
                self._active_session = session
                self._active_episode = episode
            episode.run()
            self.emit({
                "type": "done",
                "end": episode.end,
                "record_dir": str(episode.rec.dir),
                "turns": episode.turns,
                "errors": list(episode.errors),
            })
        except Exception as exc:
            self.emit({"type": "error", "message": f"{exc}\n{traceback.format_exc()}"})
            self.emit({"type": "done", "end": "error", "record_dir": "", "turns": 0, "errors": [str(exc)]})
        finally:
            llm_mod.Gateway.pieces = orig_pieces
            self.set_live(None)
            with self._lock:
                self._running = False
                self._current_task = ""
                self._active_session = None
                self._active_episode = None

    def stop(self, *, estop: bool = False) -> dict:
        self._stop_event.set()
        with self._lock:
            ep = self._active_episode
            sess = self._active_session
        if ep is not None and getattr(ep, "gateway", None) is not None:
            try:
                ep.gateway.abort()
            except Exception:
                pass
        if sess is not None:
            try:
                sess.abort_gateways()
            except Exception:
                pass
        self.emit({"type": "system", "text": "已触发急停 (STOP)，已断开模型连接" if estop else "已请求停止当前任务，已断开模型连接并保持当前位置"})
        try:
            res = self.bridge.stop(estop=estop)
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
        return {"ok": True, "bridge": res}

    def quick_home(self) -> dict:
        if not self.allow_motion_cap:
            raise PermissionError("Web UI is in read-only mode (restart with --allow-motion)")
        with self._lock:
            if self._running:
                raise RuntimeError("Stop the running task before calling Home")
        self.emit({"type": "system", "text": "正在平滑回到起始安全位 (Home)..."})
        res = self.bridge.home(dry_run=False)
        self.emit({"type": "system", "text": f"已回到安全位（耗时 {res.get('duration_s', 0)}s）"})
        return res

    def quick_ready(self) -> dict:
        if not self.allow_motion_cap:
            raise PermissionError("Web UI is in read-only mode (restart with --allow-motion)")
        with self._lock:
            if self._running:
                raise RuntimeError("Stop the running task before calling Ready")
        st = self.bridge.state()
        ready_xyz = self.robot_config.get("ready_xyz", [0.20, 0.0, 0.10])
        ready_pitch = float(self.robot_config.get("ready_pitch_deg", -75.0))
        sol = self.kin.ik(ready_xyz, pitch_deg=ready_pitch, current_q=st["joints_rad"], bounds=st["bounds_rad"])
        self.emit({"type": "system", "text": f"正在移动到俯视准备姿势 Ready ({ready_xyz})..."})
        res = self.bridge.move_joints(sol.tolist(), speed_rad_s=0.40, dry_run=False)
        self.emit({"type": "system", "text": f"已到达 Ready 姿势（耗时 {res.get('duration_s', 0)}s）"})
        return res


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Fast-RUA · SO-101 控制台</title>
<link rel="icon" href="data:,">
<style>
  :root {
    --bg: #0b0e14; --panel: #131823; --panel2: #1a2130; --border: #263044;
    --text: #e9edf5; --muted: #8b97b0; --accent: #4f8cff; --accent-soft: rgba(79,140,255,0.14);
    --green: #22c55e; --green-soft: rgba(34,197,94,0.14);
    --amber: #f59e0b; --red: #ef4444; --purple: #a78bfa; --purple-soft: rgba(167,139,250,0.12);
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column;
    -webkit-font-smoothing: antialiased;
  }
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: #2c364d; border-radius: 999px; }
  ::-webkit-scrollbar-thumb:hover { background: #3e4d6d; }

  @keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
  }
  @keyframes pulseDot {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.35); opacity: 0.45; }
  }
  @keyframes shimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
  }
  @keyframes blinkCursor {
    0%, 49% { opacity: 1; }
    50%, 100% { opacity: 0; }
  }
  .typing-cursor::after {
    content: " ▍";
    color: var(--purple);
    animation: blinkCursor 0.9s steps(1) infinite;
  }

  header {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 10px 18px; background: rgba(19, 24, 35, 0.92); backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border); z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; letter-spacing: 0.2px; }
  .badge {
    font-size: 12px; padding: 3px 10px; border-radius: 999px; font-weight: 500;
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
    transition: all 0.2s ease; display: inline-flex; align-items: center; gap: 6px;
  }
  .badge.ok { color: #86efac; border-color: rgba(34,197,94,0.4); background: rgba(5,46,22,0.75); }
  .badge.warn { color: #fde68a; border-color: rgba(245,158,11,0.4); background: rgba(69,26,3,0.75); }
  .badge.err { color: #fca5a5; border-color: rgba(239,68,68,0.4); background: rgba(69,10,10,0.75); }
  .badge.policy { color: #c4b5fd; border-color: rgba(167,139,250,0.4); background: rgba(46,16,101,0.5); }

  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    padding: 6px 13px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 500;
    transition: background 0.16s ease, border-color 0.16s ease, transform 0.1s ease, opacity 0.16s ease;
  }
  button:hover:not(:disabled) { border-color: var(--accent); background: #222b3e; }
  button:active:not(:disabled) { transform: scale(0.97); }
  button:disabled { opacity: 0.42; cursor: not-allowed; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.primary:hover:not(:disabled) { background: #3b7bff; }
  button.danger { background: var(--red); border-color: var(--red); color: #fff; font-weight: 600; }
  button.danger:hover:not(:disabled) { background: #dc2626; }

  main { flex: 1; display: grid; grid-template-columns: 43% 57%; min-height: 0; }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; overflow-y: auto; } }

  .left {
    border-right: 1px solid var(--border); padding: 12px 14px; display: flex; flex-direction: column;
    gap: 10px; overflow-y: auto; background: #0d1119;
  }
  .cam-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .cam-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
    box-shadow: 0 4px 14px rgba(0,0,0,0.22);
  }
  .cam-card.wide { grid-column: 1 / -1; }
  .cam-title {
    font-size: 12px; color: var(--muted); padding: 6px 10px; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center; background: rgba(255,255,255,0.015);
  }
  .cam-card img { width: 100%; display: block; background: #000; aspect-ratio: 16/9; object-fit: contain; }
  .cam-card.wide img { aspect-ratio: auto; height: auto; }
  .state-box {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; line-height: 1.6;
    color: #cbd5e1; white-space: pre-wrap;
  }

  .right { display: flex; flex-direction: column; min-height: 0; position: relative; }
  .chat {
    flex: 1; overflow-y: auto; padding: 16px 18px 20px; display: flex; flex-direction: column; gap: 11px;
    scroll-behavior: smooth;
  }
  .msg {
    max-width: 94%; padding: 11px 14px; border-radius: 12px; font-size: 13.5px; line-height: 1.55;
    border: 1px solid var(--border); background: var(--panel);
    animation: fadeSlideUp 0.22s ease-out both;
    box-shadow: 0 2px 10px rgba(0,0,0,0.16);
  }
  .msg.user {
    align-self: flex-end; background: linear-gradient(135deg, #1d3a66, #192f54);
    border-color: rgba(79,140,255,0.45);
  }
  .msg.system {
    align-self: center; font-size: 12px; color: var(--muted); background: rgba(255,255,255,0.02);
    border-style: dashed; box-shadow: none; padding: 7px 12px;
  }
  .msg.finish { border-color: rgba(34,197,94,0.5); background: linear-gradient(180deg, #072816, #061f11); }
  .msg.error { border-color: rgba(239,68,68,0.55); background: #270b0b; color: #fecaca; }
  .msg.policy-card {
    border-color: rgba(167,139,250,0.45);
    background: linear-gradient(180deg, rgba(35,24,66,0.75), rgba(19,24,35,0.95));
  }
  .msg.live-bubble {
    border-color: rgba(79,140,255,0.65);
    background: linear-gradient(180deg, rgba(24,36,60,0.85), rgba(19,24,35,0.96));
    box-shadow: 0 0 0 1px rgba(79,140,255,0.18), 0 6px 20px rgba(0,0,0,0.25);
  }
  .msg.live-bubble.live-policy {
    border-color: rgba(34,197,94,0.65);
    background: linear-gradient(180deg, rgba(12,42,28,0.85), rgba(19,24,35,0.96));
    box-shadow: 0 0 0 1px rgba(34,197,94,0.2), 0 6px 20px rgba(0,0,0,0.25);
  }

  .meta-row {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    font-size: 11.5px; color: var(--muted); margin-bottom: 6px;
  }
  .dot {
    width: 8px; height: 8px; border-radius: 50%; display: inline-block;
    background: var(--accent); animation: pulseDot 1.3s ease-in-out infinite;
  }
  .dot.green { background: var(--green); }
  .think-box {
    margin: 6px 0; padding: 8px 11px; border-radius: 8px;
    background: var(--purple-soft); border: 1px solid rgba(167,139,250,0.28);
    color: #ddd6fe; font-size: 13px; line-height: 1.55; white-space: pre-wrap;
  }
  .think-label {
    font-size: 11px; font-weight: 600; color: #c4b5fd; letter-spacing: 0.3px;
    margin-bottom: 4px; display: flex; align-items: center; gap: 6px;
  }
  .shimmer-bar {
    height: 3px; border-radius: 999px; margin-top: 8px; overflow: hidden;
    background: linear-gradient(90deg, transparent, rgba(79,140,255,0.7), transparent);
    background-size: 200% 100%; animation: shimmer 1.6s linear infinite;
  }
  .live-policy .shimmer-bar {
    background: linear-gradient(90deg, transparent, rgba(34,197,94,0.75), transparent);
    background-size: 200% 100%;
  }
  .timeline { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .step-pill {
    font-size: 11px; padding: 2px 8px; border-radius: 999px;
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12);
    color: #cbd5e1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    transition: all 0.2s ease;
  }
  .step-pill.active {
    background: rgba(79,140,255,0.22); border-color: rgba(79,140,255,0.75);
    color: #dbeafe; box-shadow: 0 0 8px rgba(79,140,255,0.35);
  }
  .step-pill.done { background: var(--green-soft); border-color: rgba(34,197,94,0.45); color: #86efac; }
  .prog-track {
    height: 6px; border-radius: 999px; background: rgba(255,255,255,0.08);
    overflow: hidden; margin-top: 8px;
  }
  .prog-fill {
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, #22c55e, #4f8cff);
    transition: width 0.25s ease;
  }

  details { margin: 6px 0; }
  summary { cursor: pointer; color: var(--muted); font-size: 12px; user-select: none; }
  summary:hover { color: var(--text); }
  pre {
    margin: 6px 0 0; padding: 9px 11px; background: #090c12; border: 1px solid var(--border);
    border-radius: 8px; overflow-x: auto; font-size: 12px; color: #dbeafe; white-space: pre-wrap;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; line-height: 1.5;
  }
  .snap-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }
  .snap { max-width: 320px; border-radius: 8px; border: 1px solid var(--border); display: block; }

  .scroll-btn {
    position: absolute; right: 24px; bottom: 132px; z-index: 5;
    padding: 5px 12px; border-radius: 999px; font-size: 12px;
    background: rgba(26,33,48,0.95); border: 1px solid var(--accent); color: #dbeafe;
    box-shadow: 0 4px 14px rgba(0,0,0,0.35); display: none;
  }
  .scroll-btn.show { display: inline-flex; align-items: center; gap: 4px; }

  .quick-prompts {
    display: flex; gap: 6px; flex-wrap: wrap; padding: 8px 16px 2px;
    border-top: 1px solid rgba(38,48,68,0.5); background: rgba(19,24,35,0.55);
  }
  .chip {
    font-size: 12px; padding: 4px 10px; border-radius: 999px; background: var(--panel2);
    border: 1px solid var(--border); color: var(--muted); cursor: pointer;
    transition: all 0.15s ease;
  }
  .chip:hover { color: var(--text); border-color: var(--accent); background: var(--accent-soft); }
  .composer {
    padding: 10px 16px 12px; background: var(--panel); display: flex; flex-direction: column; gap: 8px;
  }
  .composer-row { display: flex; gap: 8px; align-items: center; }
  textarea {
    flex: 1; resize: none; height: 46px; padding: 10px 12px; border-radius: 9px;
    border: 1px solid var(--border); background: var(--bg); color: var(--text);
    font-size: 14px; font-family: inherit; transition: border-color 0.15s ease;
  }
  textarea:focus { outline: none; border-color: var(--accent); }
  label.toggle { display: flex; align-items: center; gap: 6px; font-size: 12.5px; color: var(--muted); cursor: pointer; }
  .strategy-bar {
    display: flex; gap: 10px; align-items: center; flex-wrap: wrap;
    padding: 8px 16px; border-top: 1px solid rgba(38,48,68,0.65); background: rgba(19,24,35,0.85);
    font-size: 12.5px; color: var(--muted);
  }
  .strategy-bar label { display: inline-flex; align-items: center; gap: 6px; }
  .strategy-bar select {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 4px 8px; font-size: 12.5px; font-family: inherit;
    cursor: pointer;
  }
  .strategy-bar select:focus { outline: none; border-color: var(--accent); }
  .strategy-bar select:disabled { opacity: 0.5; cursor: not-allowed; }
  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(6,10,18,0.75); z-index: 50;
    display: none; align-items: center; justify-content: center; padding: 20px;
  }
  .modal-backdrop.open { display: flex; }
  .modal-card {
    width: min(860px, 94vw); max-height: 84vh; display: flex; flex-direction: column;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    box-shadow: 0 20px 50px rgba(0,0,0,0.55); overflow: hidden;
  }
  .modal-head {
    display: flex; justify-content: space-between; align-items: center;
    padding: 12px 16px; border-bottom: 1px solid var(--border); font-weight: 600; font-size: 14px;
  }
  .modal-body {
    padding: 14px 16px; overflow-y: auto; flex: 1;
  }
  .modal-body pre {
    white-space: pre-wrap; word-break: break-word; font-size: 12px; line-height: 1.55; margin: 0;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Fast-RUA · SO-101</span>
    <span id="bridgeBadge" class="badge">连接 Orin 中...</span>
    <span id="modelBadge" class="badge">加载模型...</span>
    <span id="policyBadge" class="badge policy">VLA: pi0.5</span>
  </div>
  <div class="controls">
    <button id="btnPauseCam" onclick="toggleCams()">暂停画面</button>
    <button id="btnReady" onclick="quickReady()">Ready 姿势</button>
    <button id="btnHome" onclick="quickHome()">Home 回安全位</button>
    <button id="btnStop" class="danger" onclick="stopNow(false)">STOP 停止</button>
  </div>
</header>

<main>
  <section class="left">
    <div class="cam-grid">
      <div class="cam-card wide">
        <div class="cam-title"><span>overhead (camera1 · 俯视)</span><span id="camTs"></span></div>
        <img id="img-overhead" alt="overhead" />
      </div>
      <div class="cam-card">
        <div class="cam-title"><span>wrist (camera3 · 腕部)</span></div>
        <img id="img-wrist" alt="wrist" />
      </div>
      <div class="cam-card">
        <div class="cam-title"><span>side (camera4 · 侧视)</span></div>
        <img id="img-side" alt="side" />
      </div>
    </div>
    <div class="state-box" id="stateBox">等待读取 SO-101 状态...</div>
  </section>

  <section class="right">
    <div class="chat" id="chat">
      <div id="welcomeMsg" class="msg system">已就绪。输入自然语言任务即可控制 SO-101（支持 VLA 策略或纯大模型视觉伺服）。</div>
    </div>
    <button id="scrollBtn" class="scroll-btn" onclick="scrollToBottom(true)">回到底部 ↓</button>
    <div class="quick-prompts">
      <span class="chip" onclick="fillPrompt('把右边的面包放进盘子里')">抓右边面包放盘子里</span>
      <span class="chip" onclick="fillPrompt('把中间的面包放进盘子里')">抓中间面包放盘子里</span>
      <span class="chip" onclick="fillPrompt('把左边的面包放进盘子里')">抓左边面包放盘子里</span>
      <span class="chip" onclick="fillPrompt('把桌上的面包一个个全部收进右边的盘子里')">全部收进右盘 (VLA)</span>
      <span class="chip" onclick="fillPrompt('把右边的面包放进左边的盘子里')">抓右边面包→左盘</span>
      <span class="chip" onclick="fillPrompt('把中间的面包放进左边的盘子里')">抓中间面包→左盘</span>
      <span class="chip" onclick="fillPrompt('把桌上的面包一个个全部收进左边的盘子里')">全部收进左盘</span>
      <span class="chip" onclick="fillPrompt('观察三路相机，描述桌面上有哪些物体以及它们分别在什么位置。')">观察桌面（只读）</span>
    </div>
    <div class="strategy-bar">
      <label>
        <span>控制模式</span>
        <select id="strategySelect">
          <option value="hybrid">VLA 模式 (pi0.5)</option>
          <option value="no_vla">传统运控 (无 VLA)</option>
        </select>
      </label>
    </div>
    <div class="composer">
      <div class="composer-row">
        <textarea id="promptInput" placeholder="输入给 SO-101 的指令（Enter 发送，Shift+Enter 换行）..."></textarea>
        <button id="btnSend" class="primary" onclick="sendPrompt()">发送</button>
      </div>
      <div class="composer-row" style="justify-content: space-between; flex-wrap: wrap;">
        <label class="toggle">
          <input type="checkbox" id="chkMotion" />
          <span>允许机械臂运动（需 Orin 桥接与本页均开启 --allow-motion）</span>
        </label>
        <button onclick="clearChat()" style="padding:4px 10px;font-size:12px;">清空对话</button>
      </div>
    </div>
  </section>
</main>

<script>
let nextEventId = 0;
let camsPaused = false;
let isRunning = false;
let motionRestored = false;
let strategyRestored = false;
let currentPolicyName = "pi0.5";
let lastLiveKey = "";
let latestPolicyProgress = null;
let latestAtHome = null;

const chatEl = document.getElementById("chat");
const scrollBtn = document.getElementById("scrollBtn");

function esc(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function isNearBottom() {
  return (chatEl.scrollHeight - chatEl.scrollTop - chatEl.clientHeight) < 120;
}

function scrollToBottom(force = false) {
  if (force || isNearBottom()) {
    chatEl.scrollTo({ top: chatEl.scrollHeight, behavior: force ? "smooth" : "auto" });
    scrollBtn.classList.remove("show");
  } else {
    scrollBtn.classList.add("show");
  }
}

chatEl.addEventListener("scroll", () => {
  if (isNearBottom()) scrollBtn.classList.remove("show");
});

document.getElementById("chkMotion").addEventListener("change", (e) => {
  try { localStorage.setItem("so101_allow_motion", e.target.checked ? "1" : "0"); } catch (_) {}
});

function updatePolicyBadge() {
  const mode = document.getElementById("strategySelect").value;
  const pb = document.getElementById("policyBadge");
  if (mode === "no_vla") {
    pb.className = "badge";
    pb.textContent = "传统运控 (无 VLA)";
  } else {
    pb.className = "badge policy";
    pb.textContent = "VLA: " + currentPolicyName;
  }
}

document.getElementById("strategySelect").addEventListener("change", (e) => {
  try { localStorage.setItem("so101_control_mode", e.target.value); } catch (_) {}
  updatePolicyBadge();
});

function fillPrompt(text) {
  const input = document.getElementById("promptInput");
  input.value = text;
  input.focus();
}

function startStreams() {
  const t = Date.now();
  for (const cam of ["overhead", "wrist", "side"]) {
    const maxW = cam === "overhead" ? 4096 : 480;
    document.getElementById("img-" + cam).src = `/api/stream/${cam}?fps=12&max_width=${maxW}&t=${t}`;
  }
  document.getElementById("camTs").textContent = "MJPEG · 12 FPS";
}

function toggleCams() {
  camsPaused = !camsPaused;
  document.getElementById("btnPauseCam").textContent = camsPaused ? "恢复画面" : "暂停画面";
  if (camsPaused) {
    const t = Date.now();
    for (const cam of ["overhead", "wrist", "side"]) {
      const maxW = cam === "overhead" ? 4096 : 480;
      document.getElementById("img-" + cam).src = `/api/frame/${cam}?max_width=${maxW}&t=${t}`;
    }
    document.getElementById("camTs").textContent = "已暂停";
  } else {
    startStreams();
  }
}

async function pollStatus() {
  try {
    const r = await fetch("/api/status");
    const s = await r.json();
    const bb = document.getElementById("bridgeBadge");
    document.getElementById("modelBadge").textContent = s.model || "Model";
    if (s.policy_name) currentPolicyName = s.policy_name;
    const stratSel = document.getElementById("strategySelect");
    for (const opt of stratSel.options) {
      if (opt.value === "hybrid") {
        opt.textContent = `VLA 模式 (${currentPolicyName})`;
        opt.disabled = !s.policy_configured;
      }
    }
    if (!strategyRestored) {
      strategyRestored = true;
      let savedMode = null;
      try { savedMode = localStorage.getItem("so101_control_mode"); } catch (_) {}
      const desiredMode = (s.policy_configured && savedMode && ["hybrid", "no_vla"].includes(savedMode))
        ? savedMode
        : (s.default_control_mode === "no_vla" ? "no_vla" : "hybrid");
      stratSel.value = (!s.policy_configured && desiredMode !== "no_vla") ? "no_vla" : desiredMode;
    } else if (!s.policy_configured && stratSel.value !== "no_vla") {
      stratSel.value = "no_vla";
    }
    stratSel.disabled = !!s.running;
    updatePolicyBadge();
    const chk = document.getElementById("chkMotion");
    const canMove = s.bridge_ok && s.bridge_armed && s.allow_motion_cap;
    chk.disabled = !canMove;
    if (!canMove) {
      chk.checked = false;
    } else if (!motionRestored) {
      motionRestored = true;
      try {
        if (localStorage.getItem("so101_allow_motion") === "1") chk.checked = true;
      } catch (_) {}
    }
    document.getElementById("btnReady").disabled = !canMove || s.running;
    document.getElementById("btnHome").disabled = !canMove || s.running;
    latestPolicyProgress = s.bridge_ok ? (s.policy_progress || null) : null;
    latestAtHome = s.bridge_ok ? (s.at_home ?? null) : null;
    if (s.bridge_ok) {
      bb.className = "badge " + (s.bridge_armed ? "ok" : "warn");
      bb.textContent = s.bridge_armed ? "Orin 已连接 · 已解锁运动" : "Orin 已连接 · 只读模式";
      document.getElementById("stateBox").textContent =
        `TCP xyz (m):  [${s.xyz.join(", ")}]   pitch=${s.pitch_deg}°  yaw=${s.yaw_deg}°\n` +
        `Gripper:      ${(s.gripper_opening * 100).toFixed(0)}% open\n` +
        `Joints (rad): [${s.joints_rad.join(", ")}]\n` +
        `Status:       ${s.running ? "运行中: " + s.current_task : "空闲"}`;
    } else {
      bb.className = "badge err";
      bb.textContent = "Orin 未连接";
      document.getElementById("stateBox").textContent =
        `无法连接 Orin 桥接 (${s.bridge_url})\n错误: ${s.bridge_error || "unreachable"}\n\n` +
        `请先在 Orin 上启动：\n  ~/so101_rua_bridge/run_bridge.sh --with-hardware [--allow-motion]`;
    }
  } catch (e) {}
}

function appendEvent(ev) {
  const shouldScroll = isNearBottom();
  const div = document.createElement("div");
  if (ev.type === "user") {
    div.className = "msg user";
    const modeTag = ev.control_mode === "no_vla" || ev.use_vla === false
      ? "传统运控 (无 VLA)"
      : `VLA 模式 (${currentPolicyName})`;
    div.innerHTML = `<div>${esc(ev.text)}</div>` +
      `<div style="font-size:11px;color:#93c5fd;margin-top:4px;">模式: ${ev.allow_motion ? "允许运动" : "只读"} · ${esc(modeTag)}</div>`;
  } else if (ev.type === "prompt") {
    div.className = "msg";
    const msgs = ev.messages || [];
    const roleLabel = {system: "系统提示 (system)", user: "用户输入/观察 (user)", assistant: "历史回复 (assistant)", tool: "工具回传 (tool)"};
    const items = msgs.map((m, idx) => {
      const tag = roleLabel[m.role] || m.role || "message";
      const imgTag = m.images ? ` · 附带 ${m.images} 张图片` : "";
      let body = m.text ? `<pre style="white-space:pre-wrap;margin:4px 0 0;">${esc(m.text)}</pre>` : "";
      if (m.image_urls && m.image_urls.length) {
        const imgsHtml = m.image_urls
          .filter((u) => typeof u === "string" && u.startsWith("data:image/"))
          .map((u) => `<img class="snap" style="margin-top:6px;" src="${esc(u)}" />`)
          .join("");
        body += imgsHtml;
      }
      if (m.tool_calls && m.tool_calls.length) {
        const tcTxt = m.tool_calls.map((tc) => `${tc.name}(${tc.arguments || ""})`).join("\n");
        body += `<pre style="white-space:pre-wrap;margin:4px 0 0;color:#93c5fd;">${esc(tcTxt)}</pre>`;
      }
      return `<div style="border-top:1px solid #1e293b;padding-top:6px;margin-top:6px;"><div style="font-size:11px;color:#94a3b8;font-weight:600;">#${idx + 1} ${esc(tag)}${imgTag}</div>${body}</div>`;
    }).join("");
    div.innerHTML = `<details><summary>发送给模型 · Turn ${ev.turn ?? "?"}（共 ${msgs.length} 条消息 · ${ev.images ?? 0} 张图）</summary><div style="margin-top:4px;">${items}</div></details>`;
  } else if (ev.type === "request") {
    div.className = "msg system";
    const d = ev.detail;
    const timing = [["首事件", d.first_s], ["首段内容", d.first_content_s], ["完成事件", d.stream_end_s]]
      .filter(([, seconds]) => seconds != null).map(([label, seconds]) => label + " " + seconds + "s");
    const status = d.error ? (d.status ? "HTTP " + d.status : d.error.split(":")[0]) : "完成";
    div.textContent = ["模型请求 #" + d.attempt + " · " + status + " · " + d.seconds + "s", ...timing].join(" · ");
  } else if (ev.type === "reply") {
    div.className = "msg";
    const u = ev.usage || {};
    const usageStr = u.prompt != null ? ` · tokens: 输入 ${u.prompt} / 输出 ${u.completion ?? 0}${u.reasoning ? " / 推理 " + u.reasoning : ""}` : "";
    let html = `<div class="meta-row"><span style="color:#c4b5fd;font-weight:600;">GPT 思考与决策 · Turn ${ev.turn}</span><span>${ev.seconds ?? "?"}s · calls: ${esc((ev.calls || []).join(", ") || "none")}${usageStr}</span></div>`;
    if (ev.reasoning) {
      html += `<details open><summary>模型内部推理 (${ev.reasoning.length} 字符)</summary><div class="think-box">${esc(ev.reasoning)}</div></details>`;
    }
    if (ev.text) {
      html += `<div class="think-box"><div class="think-label">视觉观察 · 推理分析 · 行动计划</div>${esc(ev.text)}</div>`;
    }
    const callDetails = ev.call_details || [];
    if (callDetails.length) {
      const callHtml = callDetails.map((c, idx) =>
        `<div style="margin-top:6px;"><div style="font-size:11px;color:#93c5fd;font-weight:600;">调用 #${idx + 1}: ${esc(c.name || "")}</div><pre style="white-space:pre-wrap;margin:3px 0 0;">${esc(c.arguments || "")}</pre></div>`
      ).join("");
      html += `<details style="margin-top:6px;"><summary>模型回传的工具调用原文 (${callDetails.length} 个)</summary>${callHtml}</details>`;
    }
    div.innerHTML = html;
  } else if (ev.type === "action" && ev.action === "so101_run_policy") {
    const d = ev.detail || {};
    div.className = "msg policy-card";
    const statusMap = {
      cycles_completed: "周期完成自动停止",
      table_cleared: "视觉确认桌面已清空 · 自动停止",
      max_duration: "达到最大时长",
      aborted: "已中止",
      dry_run: "干跑测试",
    };
    const reasonText = statusMap[d.stop_reason] || d.stop_reason || "完成";
    const pills = (d.cycle_events || []).map((ce) => {
      const isDone = String(ce.phase || "").includes("DONE");
      return `<span class="step-pill ${isDone ? "done" : ""}">${esc(ce.phase)} · ${ce.t}s</span>`;
    }).join("");
    div.innerHTML =
      `<div class="meta-row"><span style="color:#c4b5fd;font-weight:600;">pi0.5 策略执行完成</span><span>${d.duration_s ?? "?"}s · ${d.cycles_completed ?? 0} 周期</span></div>` +
      `<div style="font-size:13px;margin-bottom:4px;"><strong>指令：</strong>${esc(d.task || "")}</div>` +
      `<div style="font-size:12px;color:#cbd5e1;">状态：${esc(reasonText)} ${d.returned_home ? "· 已平滑回安全位" : ""}</div>` +
      (pills ? `<div class="timeline">${pills}</div>` : "");
  } else if (ev.type === "cell") {
    div.className = "msg";
    let html = `<details open><summary>Harness 执行 & 回传给 GPT · Python Cell #${ev.number}</summary><pre>${esc(ev.code)}</pre>`;
    if (ev.output) html += `<pre style="color:#a7f3d0;">${esc(ev.output)}</pre>`;
    if (ev.error) html += `<pre style="color:#fca5a5;">${esc(ev.error)}</pre>`;
    html += `</details>`;
    div.innerHTML = html;
  } else if (ev.type === "image") {
    div.className = "msg";
    div.innerHTML = `<div class="meta-row"><span>相机回传 → GPT · ${esc(ev.caption)}</span></div>` +
      `<img class="snap" src="data:image/jpeg;base64,${ev.jpeg_b64}" />`;
  } else if (ev.type === "finish") {
    div.className = "msg finish";
    div.innerHTML = `<strong>任务结束 (${esc(ev.status)})</strong><div style="margin-top:5px;">${esc(ev.summary)}</div>`;
  } else if (ev.type === "error") {
    div.className = "msg error";
    div.innerHTML = `<strong>错误</strong><pre>${esc(ev.message)}</pre>`;
  } else if (ev.type === "done") {
    div.className = "msg system";
    div.textContent = `回合结束 (${ev.end}) · 共 ${ev.turns} 轮` + (ev.record_dir ? ` · 记录: ${ev.record_dir}` : "");
  } else if (ev.type === "system") {
    div.className = "msg system";
    div.textContent = ev.text;
  } else {
    return;
  }
  const liveEl = document.getElementById("liveBubble");
  if (liveEl) chatEl.insertBefore(div, liveEl);
  else chatEl.appendChild(div);
  scrollToBottom(shouldScroll);
}

function ensureLiveBubble() {
  let el = document.getElementById("liveBubble");
  if (!el) {
    el = document.createElement("div");
    el.id = "liveBubble";
    el.className = "msg live-bubble";
    el.innerHTML =
      `<div class="meta-row"><span style="display:inline-flex;align-items:center;gap:7px;"><span id="liveDot" class="dot"></span><strong id="liveTitle"></strong></span><span id="liveTimer"></span></div>` +
      `<div id="liveThinkWrap" class="think-box" style="display:none;"><div class="think-label">模型实时输出</div><div id="liveThink" class="typing-cursor"></div></div>` +
      `<div id="liveHint" style="font-size:12.5px;color:#94a3b8;"></div>` +
      `<div id="livePolicyWrap" style="display:none;margin-top:6px;">` +
        `<div id="livePolicySteps" class="timeline"></div>` +
        `<div class="prog-track"><div id="liveProgFill" class="prog-fill" style="width:0%;"></div></div>` +
        `<div id="livePolicyMeta" style="font-size:11.5px;color:#94a3b8;margin-top:5px;"></div>` +
      `</div>` +
      `<div id="liveCodeWrap" style="display:none;margin-top:6px;"><div style="font-size:11px;color:#93c5fd;margin-bottom:3px;">正在生成控制代码 (Python)...</div><pre id="liveCode" class="typing-cursor"></pre></div>` +
      `<div class="shimmer-bar"></div>`;
    chatEl.appendChild(el);
  } else if (el.nextSibling) {
    chatEl.appendChild(el);
  }
  return el;
}

function renderLive(live) {
  const existing = document.getElementById("liveBubble");
  if (!live) {
    if (existing) existing.remove();
    lastLiveKey = "";
    return;
  }
  const shouldScroll = isNearBottom();
  const el = ensureLiveBubble();
  const isPolicy = live.phase === "policy";
  el.classList.toggle("live-policy", isPolicy);
  const dot = document.getElementById("liveDot");
  dot.classList.toggle("green", isPolicy);

  document.getElementById("liveTimer").textContent = `${live.elapsed_s ?? 0}s`;
  const thinkWrap = document.getElementById("liveThinkWrap");
  const thinkEl = document.getElementById("liveThink");
  const hintEl = document.getElementById("liveHint");
  const policyWrap = document.getElementById("livePolicyWrap");
  const policyStepsEl = document.getElementById("livePolicySteps");
  const progFillEl = document.getElementById("liveProgFill");
  const policyMetaEl = document.getElementById("livePolicyMeta");
  const codeWrap = document.getElementById("liveCodeWrap");
  const codeEl = document.getElementById("liveCode");

  if (isPolicy) {
    const p = latestPolicyProgress;
    const phase = p ? (p.phase || "IDLE") : "STARTING";
    const stageNames = [
      ["PICK_OPEN", "① 接近张爪"],
      ["GRASPED", "② 夹取面包"],
      ["AT_PLATE", "③ 移至右盘"],
      ["RELEASED", "④ 松爪放下"],
      ["RETURNING_HOME", "⑤ 回安全位"],
    ];
    const order = ["IDLE", "PICK_OPEN", "GRASPED", "AT_PLATE", "RELEASED", "RETURNING_HOME"];
    const curIdx = Math.max(0, order.indexOf(phase));
    let title = "pi0.5 闭环执行中";
    if (latestAtHome === true) {
      title = "机械臂位于 Home · 等待策略返回";
    } else if (phase === "RETURNING_HOME") {
      title = "pi0.5 完成抓取 · 正在回安全位";
    }
    document.getElementById("liveTitle").textContent = title;
    thinkWrap.style.display = "none";
    codeWrap.style.display = "none";
    hintEl.style.display = "block";
    hintEl.textContent = `指令: ${live.task || ""}`;
    policyWrap.style.display = "block";
    policyStepsEl.innerHTML = stageNames.map(([key, label], i) => {
      const idx = i + 1;
      const cls = idx < curIdx ? "done" : (idx === curIdx ? "active" : "");
      return `<span class="step-pill ${cls}">${label}</span>`;
    }).join("");
    const maxDur = p?.max_duration_s ?? live.max_duration_s;
    const elap = (p && typeof p.elapsed_s === "number") ? p.elapsed_s : (live.elapsed_s || 0);
    const pct = Math.min(100, Math.max(4, Math.round((elap / maxDur) * 100)));
    progFillEl.style.width = `${pct}%`;
    const stepsTxt = p ? `步数 ${p.steps} (30 Hz) · 阶段 ${phase} · 周期 ${p.cycles_completed}/${p.target_cycles || "∞"}` : "等待 Orin 更新策略进度…";
    policyMetaEl.textContent = stepsTxt;
    if (p && ["PICK_OPEN", "GRASPED", "AT_PLATE", "RELEASED"].includes(phase)) {
      const grasp = "第 " + (Number(p.cycles_completed ?? 0) + 1) + " 次抓取";
      const observed = phase === "PICK_OPEN" ? "等待夹取确认" : "策略已报告夹取";
      policyMetaEl.textContent += " · " + grasp + " · " + observed;
    }
  } else {
    policyWrap.style.display = "none";
    const callsStr = (live.calls && live.calls.length) ? ` · 准备调用 ${live.calls.join(", ")}` : "";
    document.getElementById("liveTitle").textContent = `Turn ${live.turn} 思考中${callsStr}`;
    const thinkParts = [];
    if (live.reasoning) thinkParts.push("[内部推理]\n" + live.reasoning);
    if (live.text) thinkParts.push((live.reasoning ? "[正文输出]\n" : "") + live.text);
    const combinedThink = thinkParts.join("\n\n");
    if (combinedThink) {
      thinkWrap.style.display = "block";
      thinkEl.textContent = combinedThink;
      hintEl.style.display = "none";
    } else {
      thinkWrap.style.display = "none";
      hintEl.style.display = "block";
      hintEl.textContent = "";
    }
    if (live.code) {
      codeWrap.style.display = "block";
      codeEl.textContent = live.code;
    } else {
      codeWrap.style.display = "none";
    }
  }
  if (live.phase === "model") {
    const stages = {
      connecting: "连接模型网关中",
      headers: "已收到响应头 · 等待流式事件",
      first_event: "已收到首个事件 · 等待正文或工具参数",
      content: "接收模型回复中",
      ending: "已收到完成事件 · 正在交接",
      retry: "模型请求失败 · 即将重试",
    };
    const callsStr = (live.calls && live.calls.length) ? ` · 准备调用 ${live.calls.join(", ")}` : "";
    document.getElementById("liveTitle").textContent = (stages[live.stage] || "模型请求中") + " · 第 " + live.attempt + " 次" + callsStr;
    if (live.stage === "retry") {
      thinkWrap.style.display = "none";
      codeWrap.style.display = "none";
      hintEl.style.display = "block";
      const reason = live.status ? "HTTP " + live.status : (live.error_type || "连接失败");
      hintEl.textContent = reason + " · 约 " + Math.max(0, live.wait_s - live.elapsed_s).toFixed(1) + " 秒后重试";
    }
  }
  if (live.phase === "bread_check") {
    const positions = {left: "左侧", middle: "中间", right: "右侧"};
    document.getElementById("liveTitle").textContent = "启动前核验 · " + positions[live.position] + "面包";
  }
  if (live.phase === "side_jaw_check") {
    document.getElementById("liveTitle").textContent = "侧视核验 · 检查靠内夹爪是否在面包外侧";
  }
  if (live.phase === "grasp_check") {
    document.getElementById("liveTitle").textContent = "三视角核验 · 确认是否已抓起面包";
  }
  const key = `${live.phase}|${live.reasoning?.length || 0}|${live.text?.length || 0}|${live.code?.length || 0}`;
  if (key !== lastLiveKey) {
    lastLiveKey = key;
    scrollToBottom(shouldScroll);
  }
}

async function pollEvents() {
  try {
    const r = await fetch(`/api/events?since=${nextEventId}`);
    const data = await r.json();
    for (const ev of data.events) appendEvent(ev);
    nextEventId = data.next_id;
    renderLive(data.live);
    isRunning = data.running;
    document.getElementById("btnSend").disabled = isRunning;
    document.getElementById("btnSend").textContent = isRunning ? "运行中..." : "发送";
  } catch (e) {}
}

async function sendPrompt() {
  const input = document.getElementById("promptInput");
  const text = input.value.trim();
  if (!text || isRunning) return;
  const allowMotion = document.getElementById("chkMotion").checked;
  const controlMode = document.getElementById("strategySelect").value;
  input.value = "";
  const r = await fetch("/api/chat", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      prompt: text,
      allow_motion: allowMotion,
      control_mode: controlMode,
    }),
  });
  if (!r.ok) {
    const err = await r.json().catch(() => ({error: r.statusText}));
    appendEvent({type: "error", message: err.error || "发送失败"});
  }
  pollEvents();
}

async function stopNow(estop) {
  await fetch("/api/stop", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({estop: !!estop}),
  });
  pollEvents();
}

async function quickHome() {
  const r = await fetch("/api/home", {method: "POST"});
  if (!r.ok) appendEvent({type: "error", message: (await r.json()).error});
  pollEvents();
}

async function quickReady() {
  const r = await fetch("/api/ready", {method: "POST"});
  if (!r.ok) appendEvent({type: "error", message: (await r.json()).error});
  pollEvents();
}

async function clearChat() {
  const r = await fetch("/api/clear", {method: "POST"});
  if (r.ok) {
    chatEl.innerHTML = "";
    nextEventId = 0;
  }
}

document.getElementById("promptInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendPrompt(); }
});

pollStatus();
pollEvents();
startStreams();
setInterval(pollStatus, 500);
setInterval(pollEvents, 180);
</script>
</body>
</html>
"""


def make_handler(ctrl: WebController):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8")) if raw else {}

        def do_GET(self):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            try:
                if parsed.path in ("/", "/index.html"):
                    body = HTML_PAGE.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if parsed.path == "/api/status":
                    self._send_json(HTTPStatus.OK, ctrl.status())
                    return
                if parsed.path == "/api/events":
                    since = int(qs.get("since", ["0"])[0])
                    self._send_json(HTTPStatus.OK, ctrl.get_events(since))
                    return
                if parsed.path == "/api/prompt":
                    mode = qs.get("mode", [None])[0]
                    variant = qs.get("variant", [None])[0]
                    self._send_json(HTTPStatus.OK, ctrl.get_prompt_preview(control_mode=mode, prompt_variant=variant))
                    return
                if parsed.path.startswith("/api/frame/"):
                    cam = parsed.path[len("/api/frame/"):]
                    max_w = int(qs.get("max_width", ["480"])[0])
                    jpg = ctrl.get_frame(cam, max_width=max_w)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                    return
                if parsed.path.startswith("/api/stream/"):
                    cam = parsed.path[len("/api/stream/"):]
                    fps = max(1.0, min(20.0, float(qs.get("fps", ["12"])[0])))
                    max_w = int(qs.get("max_width", ["480"])[0])
                    period = 1.0 / fps
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.end_headers()
                    while True:
                        t0 = time.monotonic()
                        try:
                            jpg = ctrl.get_frame(cam, max_width=max_w)
                        except Exception:
                            time.sleep(0.5)
                            continue
                        try:
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii")
                                + b"\r\n\r\n"
                                + jpg
                                + b"\r\n"
                            )
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            break
                        rem = period - (time.monotonic() - t0)
                        if rem > 0:
                            time.sleep(rem)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except (BrokenPipeError, ConnectionResetError):
                return
            except BridgeError as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_POST(self):
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/chat":
                    use_vla = body.get("use_vla", None)
                    res = ctrl.start_task(
                        body.get("prompt", ""),
                        allow_motion=bool(body.get("allow_motion", False)),
                        use_vla=None if use_vla is None else bool(use_vla),
                        control_mode=body.get("control_mode"),
                        prompt_variant=body.get("prompt_variant"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if parsed.path == "/api/stop":
                    res = ctrl.stop(estop=bool(body.get("estop", False)))
                    self._send_json(HTTPStatus.OK, res)
                    return
                if parsed.path == "/api/home":
                    self._send_json(HTTPStatus.OK, ctrl.quick_home())
                    return
                if parsed.path == "/api/ready":
                    self._send_json(HTTPStatus.OK, ctrl.quick_ready())
                    return
                if parsed.path == "/api/clear":
                    self._send_json(HTTPStatus.OK, ctrl.clear_events())
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except PermissionError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
            except (ValueError, RuntimeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return Handler


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[4]
    ap = argparse.ArgumentParser(description="Web Chat UI for Fast-RUA SO-101")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18520)
    ap.add_argument("--robot-config", type=Path, default=root / "config/so101.example.json")
    ap.add_argument("--config", type=Path, default=root / "config/so101.gpt62.json")
    ap.add_argument("--results", type=Path, default=root / "results")
    ap.add_argument("--allow-motion", action="store_true", help="Allow enabling robot motion from the Web UI")
    ap.add_argument("--no-vla", action="store_true", help="Default to No-VLA mode (disable pi0.5 policy)")
    args = ap.parse_args(argv)

    robot_config = json.loads(args.robot_config.read_text())
    if args.no_vla:
        robot_config["vla_only"] = False
        policy_cfg = dict(robot_config.get("policy") or {})
        policy_cfg["enabled"] = False
        robot_config["policy"] = policy_cfg
    model_config = json.loads(args.config.read_text()) if args.config and args.config.exists() else {}
    ctrl = WebController(robot_config, model_config, args.results, allow_motion_cap=args.allow_motion)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(ctrl))
    print(
        f"[SO-101 Web UI] Listening on http://{args.host}:{args.port} "
        f"(allow_motion={args.allow_motion}, use_vla={ctrl.policy_default_enabled})",
        flush=True,
    )
    try:
        server.serve_forever()
        return 0
    except KeyboardInterrupt:
        print("\n[SO-101 Web UI] Shutting down...", flush=True)
        return 0
    finally:
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
