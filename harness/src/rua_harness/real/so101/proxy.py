"""Sandboxed cell proxy for the SO-101 robot arm."""
from ...robot.proxy import Robot as BaseRobot
from ...robot.proxy import RobotError, NotExecuted, Blocked, Dropped  # noqa: F401


class Robot:
    __init__ = BaseRobot.__init__
    task = BaseRobot.task

    def state(self):
        """Current TCP xyz (nominal FK, metres), pitch/yaw/roll deg, 6 joint radians, and gripper opening (0..1)."""
        return self._call("state", (), {})

    def look(self, cams="all", *, grid=False, tile=None, note=None):
        """Capture and show images from 'overhead', 'wrist', 'side', or 'all'. Multi-cam views tile by default."""
        return self._call("look", (cams,), dict(grid=grid, tile=tile, note=note))

    def image(self, cam="overhead"):
        """Return the latest RGB numpy array from 'overhead', 'wrist', or 'side'."""
        return self._call("image", (cam,), {})

    def detect_objects(self, *, z=None, attach_image=True):
        """Auto-detect tabletop objects & trays in overhead view, attach Set-of-Marks image (#1..#N), and return exact xyz."""
        return self._call("detect_objects", (), dict(z=z, attach_image=attach_image))

    def to_world(self, cam, xy, *, z=None, pair=None):
        """Convert pixel (u, v) in a calibrated camera to base-frame xyz (plane z or two-view pair=('side', (u2, v2)))."""
        return self._call("to_world", (cam, xy), dict(z=z, pair=pair))

    def to_pixel(self, xyz, cam="overhead"):
        """Project base-frame xyz [x, y, z] onto calibrated camera pixel (u, v)."""
        return self._call("to_pixel", (xyz, cam), {})

    def goto(self, xyz=None, *, by=None, pitch_deg=None, roll_deg=None, speed=None, dry_run=False):
        """Move gripper TCP to xyz=[x,y,z] or relative by=[dx,dy,dz] (metres, base frame: +X forward, +Y left, +Z up).

        pitch_deg=-90 points the gripper straight down. Omitted pitch_deg/roll_deg keeps current orientation.
        """
        return self._call(
            "goto",
            (xyz,),
            dict(by=by, pitch_deg=pitch_deg, roll_deg=roll_deg, speed=speed, dry_run=dry_run),
        )

    def move_joints(self, target=None, *, by=None, speed=None, dry_run=False):
        """Move joints to absolute target=[q1..q5(or q6)] or relative by=[dq1..dq5(or dq6)] in radians.
        Pass None for any joint in target to keep its current angle unchanged (never use 0.0 as a placeholder)."""
        return self._call("move_joints", (target,), dict(by=by, speed=speed, dry_run=dry_run))

    def gripper(self, opening, *, dry_run=False):
        """Control gripper: 'open', 'close', or float 0.0 (closed) .. 1.0 (open)."""
        return self._call("gripper", (opening,), dict(dry_run=dry_run))

    def ready(self, *, dry_run=False):
        """Move smoothly to the overhead pre-grasp viewing pose above the workspace."""
        return self._call("ready", (), dict(dry_run=dry_run))

    def home(self, *, dry_run=False):
        """Return smoothly to the startup resting pose."""
        return self._call("home", (), dict(dry_run=dry_run))

    def run_policy(
        self,
        task,
        *,
        stop_after_cycles=1,
        max_duration_s=60.0,
        return_home=True,
        dry_run=False,
    ):
        """Run the local pi0.5 VLA policy closed-loop on Orin for a language task.

        Args:
            task: Exact language instruction for pi0.5 (e.g. 'Pick up the right bread and place it into the plate').
            stop_after_cycles: Stop automatically after N pick-and-place cycles (default 1; set 0/None for multi-item).
            max_duration_s: Hard wall-clock timeout in seconds (default 60.0, max 120.0).
            return_home: Smoothly return to home pose after finishing so overhead camera is unobstructed (default True).
            dry_run: If True, verify policy server connectivity and inference without moving motors.
        """
        return self._call(
            "run_policy",
            (task,),
            dict(
                stop_after_cycles=stop_after_cycles,
                max_duration_s=max_duration_s,
                return_home=return_home,
                dry_run=dry_run,
            ),
        )

    def wait(self, seconds=0.5):
        """Wait passively for seconds (0.05..5.0)."""
        return self._call("wait", (seconds,), {})

    def __repr__(self):
        return "SO-101: run_policy, goto, move_joints, gripper, ready, home, wait | look, image | state, task"
