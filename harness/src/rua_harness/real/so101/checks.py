"""SO-101 VLM visual checks (bread present, table cleared, side-jaw clearance, grasp held) run through
a short-lived non-streaming gateway that the session can abort."""
from __future__ import annotations

import re
import time

import numpy as np

from ...runtime.conversation import Conversation
from ...runtime.llm import AnthropicGateway, Gateway, GatewayError


class ChecksMixin:
    """Needs on self: _check_gateways, _check_gateways_lock (set up by the session's __init__)."""

    def abort_gateways(self) -> None:
        with self._check_gateways_lock:
            gateways = list(self._check_gateways)
        for gw in gateways:
            try:
                gw.abort()
            except Exception:
                pass

    def _new_check_gateway(self, settings, *, timeout_s: float):
        options = {
            "stream": False,
            "request_timeout_s": timeout_s,
            "retries": 1,
            "reasoning_effort": "low" if settings.reasoning_effort else settings.reasoning_effort,
            "max_tokens": min(256, int(settings.max_tokens or 256)),
            "ca_file": settings.ca_file or None,
        }
        if settings.api == "anthropic":
            gateway_type = AnthropicGateway
        elif settings.responses:
            from ...runtime.responses import ResponsesGateway

            gateway_type = ResponsesGateway
            options["stream"] = True
            options["first_content_timeout_s"] = min(timeout_s, float(settings.first_content_timeout_s or timeout_s))
        else:
            gateway_type = Gateway
        if settings.api != "anthropic":
            options["proxy"] = settings.api_proxy or None
        return gateway_type(settings.api_base, settings.api_key(), settings.model, **options)

    def _check_bread(self, settings, image, position: str) -> str:
        if np.percentile(image, 99) < 20:
            return "unknown"
        zone_hint = (
            f" If a highlighted box labeled {position.upper()} is drawn on the image, inspect inside that box."
            if self.host is not None and position in self.host.zones
            else ""
        )
        system = (
            "Check one fixed bread pickup spot in the overhead image. Left, middle, and right are "
            "fixed table positions from the camera's perspective, between the white tray on the "
            "left and the green plate on the right. Never rank the remaining breads to infer a "
            "position. Ignore bread inside either tray or plate." + zone_hint + " Return only PRESENT if bread is "
            "clearly visible at the requested spot, ABSENT if the spot is clearly visible and "
            "contains no bread, or UNKNOWN if the image or position is ambiguous."
        )
        conv = Conversation(system, quality=settings.jpeg_quality)
        conv.user(f"Check the fixed {position} pickup spot.", [conv.picture(image, "Current overhead view")])
        timeout_s = min(15.0, max(5.0, float(settings.request_timeout_s)))
        gateway = self._new_check_gateway(settings, timeout_s=timeout_s)
        with self._check_gateways_lock:
            self._check_gateways.add(gateway)
        try:
            reply = gateway.ask(conv.wire(), [], deadline=time.monotonic() + timeout_s * 2.0, stop=lambda: self.over)
        except GatewayError as exc:
            self.rec.event({"kind": "so101_bread_check_error", "error": str(exc)})
            return "unknown"
        finally:
            with self._check_gateways_lock:
                self._check_gateways.discard(gateway)
            gateway.close()
        text = (reply.text or "").strip().lower()
        matches = re.findall(r"\b(present|absent|unknown)\b", text)
        if not reply.calls and matches:
            return matches[-1]
        return "unknown"

    def _check_table_cleared(self, settings, overhead, wrist=None, *, stop_event=None) -> str:
        if overhead is None or not getattr(overhead, "size", 0) or np.percentile(overhead, 99) < 20:
            return "unknown"
        system = (
            "Check whether ALL bread has been cleared from the table into the green plate on the right. "
            "Inspect the entire table pickup area outside the right green plate (left, middle, and right spots), "
            "and check whether the robot gripper is currently holding any bread. "
            "Ignore bread that is already inside the green plate on the right. "
            "Return only CLEARED if no bread remains on the table outside the right plate AND the gripper is empty, "
            "REMAINING if any bread is still on the table outside the right plate or held in the gripper, "
            "or UNKNOWN if the view is occluded or unclear."
        )
        conv = Conversation(system, quality=settings.jpeg_quality)
        pics = [conv.picture(overhead, "Current overhead view")]
        if wrist is not None and getattr(wrist, "size", 0) and np.percentile(wrist, 99) >= 20:
            pics.append(conv.picture(wrist, "Current wrist camera view"))
        conv.user("Is the table cleared of all bread outside the right plate and is the gripper empty?", pics)
        timeout_s = min(15.0, max(5.0, float(settings.request_timeout_s)))
        gateway = self._new_check_gateway(settings, timeout_s=timeout_s)
        with self._check_gateways_lock:
            self._check_gateways.add(gateway)
        try:
            reply = gateway.ask(
                conv.wire(),
                [],
                deadline=time.monotonic() + timeout_s * 2.0,
                stop=lambda: self.over or (stop_event is not None and stop_event.is_set()),
            )
        except GatewayError as exc:
            self.rec.event({"kind": "so101_policy_check_error", "error": str(exc)})
            return "unknown"
        finally:
            with self._check_gateways_lock:
                self._check_gateways.discard(gateway)
            gateway.close()
        text = (reply.text or "").strip().lower()
        matches = re.findall(r"\b(cleared|remaining|unknown)\b", text)
        if not reply.calls and matches:
            return matches[-1]
        return "unknown"

    def _check_side_jaw(self, settings, side_img) -> str:
        if side_img is None or not getattr(side_img, "size", 0) or np.percentile(side_img, 99) < 20:
            return "unknown"
        system = (
            "You are a robot safety verifier inspecting ONLY the side camera (camera4) of an SO-101 robot arm "
            "whose gripper jaws are currently OPEN above a piece of bread before descending or closing. "
            "In this side view, the robot arm base is on the LEFT (-X) and forward across the table is to the RIGHT (+X). "
            "The two open gripper jaws straddle the bread left-to-right: "
            "the LEFT jaw is the inner/arm-side jaw (closer to the robot base), and the RIGHT jaw is the outer/far jaw. "
            "Check carefully whether BOTH open jaws — ESPECIALLY the LEFT (inner/arm-side) jaw — are cleanly OUTSIDE the bread "
            "so the bread sits strictly in the open gap between the two jaws. "
            "Return ONLY one token:\n"
            "- INNER_JAW_ON_BREAD if the LEFT (inner/arm-side) jaw is over, overlapping, or touching the top of the bread (bread sticks out to the left of the left jaw);\n"
            "- OUTER_JAW_ON_BREAD if the RIGHT (outer/far) jaw is over, overlapping, or touching the top of the bread;\n"
            "- CLEAR if BOTH open jaws are clearly outside the bread on opposite sides and safe to descend/close;\n"
            "- UNKNOWN if no bread is visible under the gripper or the view is too occluded to judge."
        )
        conv = Conversation(system, quality=settings.jpeg_quality)
        conv.user(
            "Check the side camera (camera4): is the inner/arm-side (left) jaw or outer (right) jaw over the bread, or are both open jaws clearly outside the bread?",
            [conv.picture(side_img, "Current side view (camera4)")],
        )
        timeout_s = min(15.0, max(5.0, float(settings.request_timeout_s)))
        gateway = self._new_check_gateway(settings, timeout_s=timeout_s)
        with self._check_gateways_lock:
            self._check_gateways.add(gateway)
        try:
            reply = gateway.ask(conv.wire(), [], deadline=time.monotonic() + timeout_s * 2.0, stop=lambda: self.over)
        except GatewayError as exc:
            self.rec.event({"kind": "so101_side_jaw_check_error", "error": str(exc)})
            return "unknown"
        finally:
            with self._check_gateways_lock:
                self._check_gateways.discard(gateway)
            gateway.close()
        text = (reply.text or "").strip().upper()
        matches = re.findall(r"\b(INNER_JAW_ON_BREAD|OUTER_JAW_ON_BREAD|CLEAR|UNKNOWN)\b", text)
        if not reply.calls and matches:
            return matches[-1].lower()
        return "unknown"

    def _check_grasp_held(self, settings, imgs: dict) -> str:
        overhead = imgs.get("overhead")
        side = imgs.get("side")
        pics = []
        conv = Conversation(
            "You are a robot grasp verifier inspecting overhead (camera1) and side (camera4) "
            "immediately after the SO-101 robot arm closed its gripper and lifted up. "
            "Determine whether the gripper is CURRENTLY HOLDING a piece of bread in mid-air. "
            "Check both views together: in side (camera4), is bread visibly lifted off the table in mid-air with the gripper? "
            "In overhead (camera1), is the bread gone from its original tabletop spot / lifted with the gripper? "
            "Return ONLY one token: HELD (clearly holding bread in mid-air), EMPTY (jaws are empty or bread stayed on the table), or UNKNOWN.",
            quality=settings.jpeg_quality,
        )
        for img, label in (
            (overhead, "Current overhead view (camera1)"),
            (side, "Current side view (camera4)"),
        ):
            if img is not None and getattr(img, "size", 0) and np.percentile(img, 99) >= 20:
                pics.append(conv.picture(img, label))
        if not pics:
            return "unknown"
        conv.user("Is the robot gripper currently holding bread in mid-air? Answer HELD, EMPTY, or UNKNOWN.", pics)
        timeout_s = min(15.0, max(5.0, float(settings.request_timeout_s)))
        gateway = self._new_check_gateway(settings, timeout_s=timeout_s)
        with self._check_gateways_lock:
            self._check_gateways.add(gateway)
        try:
            reply = gateway.ask(conv.wire(), [], deadline=time.monotonic() + timeout_s * 2.0, stop=lambda: self.over)
        except GatewayError as exc:
            self.rec.event({"kind": "so101_grasp_check_error", "error": str(exc)})
            return "unknown"
        finally:
            with self._check_gateways_lock:
                self._check_gateways.discard(gateway)
            gateway.close()
        text = (reply.text or "").strip().upper()
        matches = re.findall(r"\b(HELD|EMPTY|UNKNOWN)\b", text)
        if not reply.calls and matches:
            return matches[-1].lower()
        return "unknown"
