"""SO-101 perception: bridge camera refresh, calibrated pixel<->world geometry, tabletop detection, look()."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ...errors import Refused
from ...vision import overlay

CAMERA_ALIASES = {
    "overhead": "camera1",
    "top": "camera1",
    "camera1": "camera1",
    "wrist": "camera3",
    "camera3": "camera3",
    "side": "camera4",
    "right": "camera4",
    "camera4": "camera4",
}
CANONICAL_CAMS = ["overhead", "wrist", "side"]
CAM_TO_BRIDGE = {"overhead": "camera1", "wrist": "camera3", "side": "camera4"}
BRIDGE_TO_CAM = {v: k for k, v in CAM_TO_BRIDGE.items()}


class VisionMixin:
    """Needs on self: bridge, calibration, zones, policy_enabled, max_image_width, attach, log,
    _last_images, _last_state."""

    def refresh(self, cams: list[str] | None = None) -> dict[str, np.ndarray]:
        req_cams = [CAM_TO_BRIDGE[self._norm_cam(c)] for c in (cams or CANONICAL_CAMS)]
        raw_imgs, st = self.bridge.images(req_cams, max_width=self.max_image_width)
        self._last_state = st
        out: dict[str, np.ndarray] = {}
        for bname, arr in raw_imgs.items():
            cname = BRIDGE_TO_CAM.get(bname, bname)
            self._last_images[cname] = arr
            out[cname] = arr
        return out


    def _norm_cam(self, name: str) -> str:
        key = str(name).strip().lower()
        if key not in CAMERA_ALIASES:
            raise ValueError(f"Unknown camera {name!r}; use one of {CANONICAL_CAMS} (or camera1/camera3/camera4)")
        return BRIDGE_TO_CAM[CAMERA_ALIASES[key]]


    def _cam_ray_base(self, cam: str, xy: list[float] | tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        cname = self._norm_cam(cam)
        if not self.calibration or cname not in self.calibration.get("cameras", {}):
            raise Refused(f"Camera {cname!r} is not calibrated yet; run harness/scripts/calibrate_so101.py first")
        cal = self.calibration["cameras"][cname]
        if "T_base_cam" not in cal:
            raise Refused(f"Camera {cname!r} has intrinsics only (no T_base_cam extrinsics)")
        u, v = float(xy[0]), float(xy[1])
        # Scale from shown image coordinates to calibrated image coordinates
        shown = self._last_images.get(cname)
        if shown is not None:
            sx = float(cal["width"]) / float(shown.shape[1])
            sy = float(cal["height"]) / float(shown.shape[0])
            u, v = u * sx, v * sy
        K = np.asarray(cal["K"], dtype=np.float64)
        dist = np.asarray(cal["dist"], dtype=np.float64)
        undist = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, dist)
        xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])
        d_cam = np.array([xn, yn, 1.0], dtype=np.float64)
        d_cam /= np.linalg.norm(d_cam)
        T = np.asarray(cal["T_base_cam"], dtype=np.float64)
        origin = T[:3, 3].copy()
        direction = T[:3, :3] @ d_cam
        direction /= np.linalg.norm(direction)
        return origin, direction

    def to_world(self, cam: str, xy, *, z: float | None = None, pair=None) -> dict:
        o1, d1 = self._cam_ray_base(cam, xy)
        if pair is not None:
            cam2, xy2 = pair
            o2, d2 = self._cam_ray_base(cam2, xy2)
            # Closest point between two 3D rays o1 + s*d1 and o2 + t*d2
            w0 = o1 - o2
            a = float(np.dot(d1, d1))
            b = float(np.dot(d1, d2))
            c = float(np.dot(d2, d2))
            d = float(np.dot(d1, w0))
            e = float(np.dot(d2, w0))
            denom = a * c - b * b
            if abs(denom) < 1e-8:
                raise ValueError("Two camera rays are nearly parallel; cannot triangulate")
            s = (b * e - c * d) / denom
            t = (a * e - b * d) / denom
            p1, p2 = o1 + s * d1, o2 + t * d2
            mid = 0.5 * (p1 + p2)
            gap_mm = float(np.linalg.norm(p1 - p2) * 1000.0)
            return {
                "xyz": [round(float(v), 4) for v in mid],
                "method": "two_view_triangulation",
                "ray_gap_mm": round(gap_mm, 1),
            }
        target_z = float(self.calibration.get("table_z_m", 0.0) + 0.015) if z is None else float(z)
        if abs(d1[2]) < 1e-5:
            raise ValueError("Camera ray is parallel to the horizontal plane")
        s = (target_z - o1[2]) / d1[2]
        if s <= 0:
            raise ValueError("Target plane lies behind the camera")
        pt = o1 + s * d1
        return {
            "xyz": [round(float(v), 4) for v in pt],
            "method": "plane_intersection",
            "z_m": round(target_z, 4),
        }

    def to_pixel(self, xyz, cam: str = "overhead") -> tuple[float, float] | None:
        cname = self._norm_cam(cam)
        if not self.calibration or cname not in self.calibration.get("cameras", {}):
            raise Refused(f"Camera {cname!r} is not calibrated yet")
        cal = self.calibration["cameras"][cname]
        if "T_base_cam" not in cal:
            raise Refused(f"Camera {cname!r} has no T_base_cam extrinsics")
        T_cam_base = np.linalg.inv(np.asarray(cal["T_base_cam"], dtype=np.float64))
        p_base = np.array([float(xyz[0]), float(xyz[1]), float(xyz[2]), 1.0], dtype=np.float64)
        p_cam = (T_cam_base @ p_base)[:3]
        if p_cam[2] <= 1e-4:
            return None
        K = np.asarray(cal["K"], dtype=np.float64)
        dist = np.asarray(cal["dist"], dtype=np.float64)
        proj, _ = cv2.projectPoints(p_cam.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
        u, v = float(proj[0, 0, 0]), float(proj[0, 0, 1])
        shown = self._last_images.get(cname)
        if shown is not None:
            u *= float(shown.shape[1]) / float(cal["width"])
            v *= float(shown.shape[0]) / float(cal["height"])
        return (round(u, 1), round(v, 1))

    def image(self, cam: str = "overhead") -> np.ndarray:
        cname = self._norm_cam(cam)
        imgs = self.refresh([cname])
        return imgs[cname].copy()

    def detect_objects(self, *, z: float | None = None, attach_image: bool = True) -> list[dict]:
        """Segment tabletop objects & trays in overhead view, annotate #1..#N, and return exact xyz."""
        imgs = self.refresh(["overhead"])
        rgb = imgs["overhead"]
        h, w = rgb.shape[:2]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        fg = ((hsv[:, :, 2] >= 85) | ((hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 55))).astype(np.uint8) * 255
        roi = np.zeros_like(fg)
        y0, y1 = int(h * 0.28), int(h * 0.84)
        x0, x1 = int(w * 0.19), int(w * 0.94)
        roi[y0:y1, x0:x1] = fg[y0:y1, x0:x1]
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, k)
        roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, k)
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = (w * h) * 0.0025

        raw_objs = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if x + bw >= x1 - 2 and bw < w * 0.12:
                continue
            M = cv2.moments(cnt)
            if M["m00"] <= 0:
                continue
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
            mask = np.zeros((h, w), np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            mh, ms, mv = cv2.mean(hsv, mask=mask)[:3]
            # Skip white robot arm body touching the bottom edge
            if y + bh >= y1 - 2 and ms < 45 and area < (w * h) * 0.04:
                continue
            rect = cv2.minAreaRect(cnt)
            (rw, rh), ang = rect[1], rect[2]
            if rw < rh:
                ang += 90.0
            kind = "tray" if area > (w * h) * 0.04 else "object"
            if ms < 25:
                color = "white"
            elif 10 <= mh <= 35:
                color = "yellow/orange"
            elif 35 < mh <= 85:
                color = "green"
            elif 85 < mh <= 130:
                color = "blue"
            else:
                color = "red/other"
            raw_objs.append((cx, cy, area, kind, color, round(float(ang), 1), cnt))

        raw_objs.sort(key=lambda t: t[0])
        vis = rgb.copy()
        results: list[dict] = []
        for idx, (cx, cy, area, kind, color, ang, cnt) in enumerate(raw_objs, 1):
            item: dict[str, Any] = {
                "id": idx,
                "kind": kind,
                "color": color,
                "pixel_uv": [round(cx, 1), round(cy, 1)],
                "area_px": int(round(area)),
                "angle_deg": ang,
            }
            if self.calibration is not None and "overhead" in self.calibration.get("cameras", {}):
                try:
                    item["xyz"] = self.to_world("overhead", (cx, cy), z=z)["xyz"]
                except Exception as exc:
                    item["xyz_error"] = str(exc)
            results.append(item)
            col = (0, 220, 120) if kind == "tray" else (255, 220, 0)
            cv2.drawContours(vis, [cnt], -1, col, 2)
            icx, icy = int(round(cx)), int(round(cy))
            cv2.drawMarker(vis, (icx, icy), (255, 40, 40), cv2.MARKER_CROSS, 12, 2)
            label = f"#{idx}"
            cv2.rectangle(vis, (icx + 6, icy - 18), (icx + 34, icy - 2), (0, 0, 0), -1)
            cv2.putText(vis, label, (icx + 8, icy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        if attach_image:
            self.attach("look", vis, f"SO-101 overhead detect_objects ({len(results)} items)")
        self.log({"kind": "so101_detect_objects", "count": len(results), "objects": results})
        return results

    def annotate_zones(self, rgb: np.ndarray, *, highlight: str | None = None) -> np.ndarray:
        """Draw configured normalized [x0, y0, x1, y1] workspace zone boxes on an overhead image."""
        if not self.zones:
            return rgb
        vis = rgb.copy()
        h, w = vis.shape[:2]
        hl = None if highlight is None else str(highlight).strip().lower()
        for name, (x0, y0, x1, y1) in self.zones.items():
            px0, py0 = int(round(np.clip(x0, 0.0, 1.0) * w)), int(round(np.clip(y0, 0.0, 1.0) * h))
            px1, py1 = int(round(np.clip(x1, 0.0, 1.0) * w)), int(round(np.clip(y1, 0.0, 1.0) * h))
            is_hl = hl is not None and name == hl
            color = (255, 80, 40) if is_hl else (80, 220, 255)
            thickness = 3 if is_hl else 1
            cv2.rectangle(vis, (px0, py0), (px1, py1), color, thickness)
            label = name.upper()
            cv2.rectangle(vis, (px0, max(0, py0 - 18)), (px0 + 10 * len(label) + 8, py0), (0, 0, 0), -1)
            cv2.putText(vis, label, (px0 + 4, max(12, py0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        return vis

    def look(self, cams: str | list[str] = "all", *, grid: bool = False, tile: bool | None = None,
             note: str | None = None) -> dict:
        if cams in ("all", None):
            names = ["overhead", "side"] if not self.policy_enabled else list(CANONICAL_CAMS)
        elif isinstance(cams, str):
            names = [self._norm_cam(cams)]
        else:
            names = [self._norm_cam(c) for c in cams]
        imgs = self.refresh(names)
        rendered: list[tuple[str, np.ndarray]] = []
        for cname in names:
            src = self.annotate_zones(imgs[cname]) if cname == "overhead" else imgs[cname]
            im, _ = overlay.render(src, cam=cname, grid=bool(grid))
            rendered.append((cname, im))
        use_tile = (len(rendered) > 1) if tile is None else bool(tile)
        if use_tile and len(rendered) > 1:
            self.attach("look", overlay.side_by_side([im for _, im in rendered]), f"SO-101 {names}: {note or ''}")
        else:
            for cname, im in rendered:
                self.attach("look", im, f"SO-101 {cname}: {note or ''}")
        return {"cameras": names, "grid": bool(grid), "tile": use_tile}
