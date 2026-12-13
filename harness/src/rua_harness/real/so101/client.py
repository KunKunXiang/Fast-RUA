"""HTTP client for the standalone Orin SO-101 ROS 2 bridge (~/so101_rua_bridge/bridge.py)."""
from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from typing import Any

import cv2
import numpy as np


class BridgeError(RuntimeError):
    """Raised when the Orin SO-101 bridge returns an error or is unreachable."""


class SO101BridgeClient:
    def __init__(self, base_url: str, *, timeout_s: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.write_calls = 0

    def _request(self, method: str, path: str, payload: dict | None = None, *, timeout_s: float | None = None) -> Any:
        url = f"{self.base_url}{path}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        try:
            with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                raw = resp.read()
                ctype = resp.headers.get("Content-Type", "")
                if "application/json" in ctype:
                    return json.loads(raw.decode("utf-8"))
                return raw
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                msg = json.loads(body).get("error", body)
            except Exception:
                msg = body
            raise BridgeError(f"HTTP {exc.code} from {path}: {msg}") from exc
        except Exception as exc:
            raise BridgeError(f"Bridge request {method} {url} failed: {exc}") from exc

    def health(self) -> dict:
        return self._request("GET", "/health")

    def state(self) -> dict:
        return self._request("GET", "/state")

    def images(self, cams: list[str] | None = None, *, max_width: int = 640) -> tuple[dict[str, np.ndarray], dict]:
        query = [f"max_width={int(max_width)}"]
        if cams:
            for c in cams:
                query.append(f"cams={c}")
        resp = self._request("GET", f"/images?{'&'.join(query)}")
        decoded: dict[str, np.ndarray] = {}
        for name, b64 in resp["images"].items():
            buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                raise BridgeError(f"Failed to decode JPEG for camera {name}")
            decoded[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return decoded, resp["state"]

    def move_joints(self, target: list[float], *, speed_rad_s: float = 0.45, dry_run: bool = False) -> dict:
        if not dry_run:
            self.write_calls += 1
        return self._request(
            "POST",
            "/move_joints",
            {"target": [float(x) for x in target], "speed_rad_s": float(speed_rad_s), "dry_run": bool(dry_run)},
        )

    def gripper(self, opening: float, *, speed_rad_s: float = 0.65, dry_run: bool = False) -> dict:
        if not dry_run:
            self.write_calls += 1
        return self._request(
            "POST",
            "/gripper",
            {"opening": float(opening), "speed_rad_s": float(speed_rad_s), "dry_run": bool(dry_run)},
        )

    def home(self, *, speed_rad_s: float = 0.80, dry_run: bool = False) -> dict:
        if not dry_run:
            self.write_calls += 1
        return self._request(
            "POST",
            "/home",
            {"speed_rad_s": float(speed_rad_s), "dry_run": bool(dry_run)},
        )

    def run_policy(
        self,
        task: str,
        *,
        policy_host: str = "192.168.1.66",
        policy_port: int = 8010,
        max_duration_s: float = 60.0,
        stop_after_cycles: int | None = 1,
        return_home: bool = True,
        max_velocity: float = 0.8,
        max_step: float = 0.08,
        max_accel: float = 4.0,
        blend_steps: int = 3,
        hz: float = 30.0,
        command_hz: float = 60.0,
        infer_lead_steps: int = 3,
        smooth_passes: int = 0,
        use_rtc: bool | None = None,
        dry_run: bool = False,
        cycle_config: dict | None = None,
    ) -> dict:
        if not dry_run:
            self.write_calls += 1
        payload: dict[str, Any] = {
            "task": str(task),
            "policy_host": str(policy_host),
            "policy_port": int(policy_port),
            "max_duration_s": float(max_duration_s),
            "stop_after_cycles": stop_after_cycles,
            "return_home": bool(return_home),
            "max_velocity": float(max_velocity),
            "max_step": float(max_step),
            "max_accel": float(max_accel),
            "blend_steps": int(blend_steps),
            "hz": float(hz),
            "command_hz": float(command_hz),
            "infer_lead_steps": int(infer_lead_steps),
            "smooth_passes": int(smooth_passes),
            "use_rtc": use_rtc,
            "dry_run": bool(dry_run),
        }
        if cycle_config is not None:
            payload["cycle_config"] = dict(cycle_config)
        http_timeout = max(self.timeout_s, float(max_duration_s) + 35.0)
        return self._request("POST", "/run_policy", payload, timeout_s=http_timeout)

    def stop(self, *, estop: bool = False) -> dict:
        return self._request("POST", "/stop", {"estop": bool(estop)})
