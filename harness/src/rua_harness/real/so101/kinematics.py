"""Analytic 5-DOF forward and inverse kinematics for the SO-101 robot arm.

Base frame convention:
  +X: forward (from arm base toward table center)
  +Y: left (toward the left side of the workspace)
  +Z: up (perpendicular to the table)

Joint conventions (radians, matching so101_driver / R12253102.json):
  q[0] shoulder_pan  : base yaw; yaw = pan_sign * q[0] (default pan_sign = -1.0)
  q[1] shoulder_lift : 0 = upper arm vertical up (+Z); +q[1] tilts forward (+r)
  q[2] elbow_flex    : 0 = forearm horizontal (+r) when q[1]=0; +q[2] bends down
  q[3] wrist_flex    : +q[3] pitches gripper downward; q[1]+q[2]+q[3] = +pi/2 points straight down (-Z)
  q[4] wrist_roll    : axial rotation around gripper axis
  q[5] gripper       : negative = closed, positive = open
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SO101Kinematics:
    r0: float = 0.0388       # horizontal offset from base axis to shoulder_lift pivot (m)
    z0: float = 0.1160       # height of shoulder_lift pivot above base mounting surface (m)
    l1: float = 0.1160       # shoulder_lift to elbow_flex link length (m)
    l2: float = 0.1349       # elbow_flex to wrist_flex link length (m)
    l3: float = 0.1550       # wrist_flex to gripper fingertip TCP length (m)
    pan_sign: float = -1.0   # +1 or -1 depending on shoulder_pan servo direction

    def fk(self, q: np.ndarray | list[float]) -> dict:
        q = np.asarray(q, dtype=np.float64)
        yaw = self.pan_sign * float(q[0])
        alpha1 = math.pi / 2.0 - float(q[1])
        alpha2 = -float(q[1]) - float(q[2])
        alpha3 = alpha2 - float(q[3])  # gripper elevation angle from horizontal (-pi/2 = straight down)

        r_elbow = self.r0 + self.l1 * math.cos(alpha1)
        z_elbow = self.z0 + self.l1 * math.sin(alpha1)

        r_wrist = r_elbow + self.l2 * math.cos(alpha2)
        z_wrist = z_elbow + self.l2 * math.sin(alpha2)

        r_tcp = r_wrist + self.l3 * math.cos(alpha3)
        z_tcp = z_wrist + self.l3 * math.sin(alpha3)

        x = r_tcp * math.cos(yaw)
        y = r_tcp * math.sin(yaw)
        return {
            "xyz": [round(x, 4), round(y, 4), round(z_tcp, 4)],
            "wrist_xyz": [
                round(r_wrist * math.cos(yaw), 4),
                round(r_wrist * math.sin(yaw), 4),
                round(z_wrist, 4),
            ],
            "yaw_deg": round(math.degrees(yaw), 2),
            "pitch_deg": round(math.degrees(alpha3), 2),
            "roll_deg": round(math.degrees(float(q[4])), 2),
        }

    def ik(
        self,
        xyz: list[float] | np.ndarray,
        *,
        pitch_deg: float = -90.0,
        roll_deg: float | None = None,
        current_q: list[float] | np.ndarray | None = None,
        bounds: list[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        x, y, z = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        r_tcp = math.hypot(x, y)
        if r_tcp < 1e-4:
            yaw = self.pan_sign * float(current_q[0]) if current_q is not None else 0.0
        else:
            yaw = math.atan2(y, x)
        q1 = self.pan_sign * yaw

        pitch = math.radians(float(pitch_deg))
        r_wrist = r_tcp - self.l3 * math.cos(pitch)
        z_wrist = z - self.l3 * math.sin(pitch)

        dr = r_wrist - self.r0
        dz = z_wrist - self.z0
        d = math.hypot(dr, dz)
        max_reach = self.l1 + self.l2 - 1e-4
        min_reach = abs(self.l1 - self.l2) + 1e-4
        if d > max_reach or d < min_reach:
            raise ValueError(
                f"Target xyz={[round(x, 3), round(y, 3), round(z, 3)]} (pitch={pitch_deg} deg) "
                f"is out of reach: wrist distance {d:.3f} m not in [{min_reach:.3f}, {max_reach:.3f}] m"
            )

        # Law of cosines: angle between upper arm and forearm
        # alpha2 = alpha1 - q3 - pi/2 -> cos(q3 + pi/2) = -sin(q3)
        cos_gamma = (d * d - self.l1 * self.l1 - self.l2 * self.l2) / (2.0 * self.l1 * self.l2)
        cos_gamma = max(-1.0, min(1.0, cos_gamma))
        # Elbow-up branch: forearm bends downward relative to upper arm (gamma in [0, pi])
        gamma = math.acos(cos_gamma)  # alpha1 - alpha2 = gamma = q3 + pi/2
        q3 = gamma - math.pi / 2.0

        phi = math.atan2(dz, dr)
        beta = math.atan2(self.l2 * math.sin(gamma), self.l1 + self.l2 * math.cos(gamma))
        alpha1 = phi + beta
        q2 = math.pi / 2.0 - alpha1
        q4 = -(q2 + q3 + pitch)

        if roll_deg is not None:
            q5 = math.radians(float(roll_deg))
        elif current_q is not None:
            q5 = float(current_q[4])
        else:
            q5 = 0.0

        q6 = float(current_q[5]) if current_q is not None else 0.0
        sol = np.asarray([q1, q2, q3, q4, q5, q6], dtype=np.float64)

        if bounds is not None:
            b = np.asarray(bounds, dtype=np.float64)
            names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
            for idx in range(5):
                if abs(sol[idx]) > b[idx] + 1e-3:
                    raise ValueError(
                        f"IK solution exceeds joint limit for {names[idx]}: "
                        f"{sol[idx]:.3f} rad not in [{-b[idx]:.3f}, {b[idx]:.3f}]"
                    )
            sol[:5] = np.clip(sol[:5], -b[:5], b[:5])
        return sol

    def ik_best_pitch(
        self,
        xyz: list[float] | np.ndarray,
        *,
        preferred_pitch_deg: float = -80.0,
        roll_deg: float | None = None,
        current_q: list[float] | np.ndarray | None = None,
        bounds: list[float] | np.ndarray | None = None,
        min_pitch_deg: float = -105.0,
        max_pitch_deg: float = -20.0,
    ) -> tuple[np.ndarray, float]:
        """Solve IK at preferred_pitch_deg, or relax pitch to the nearest reachable angle."""
        try:
            return (
                self.ik(xyz, pitch_deg=preferred_pitch_deg, roll_deg=roll_deg, current_q=current_q, bounds=bounds),
                float(preferred_pitch_deg),
            )
        except ValueError as first_err:
            for dp in range(5, 86, 5):
                for cand in (preferred_pitch_deg + dp, preferred_pitch_deg - dp):
                    if not (min_pitch_deg <= cand <= max_pitch_deg):
                        continue
                    try:
                        sol = self.ik(xyz, pitch_deg=cand, roll_deg=roll_deg, current_q=current_q, bounds=bounds)
                        return sol, float(cand)
                    except ValueError:
                        continue
            raise first_err
