## Cameras
- `overhead` (`camera1`): Fixed top-down camera covering the entire table, the white tray on the left (`+Y`), the green tray on the right (`-Y`), and the SO-101 arm base at the bottom center.
- `wrist` (`camera3`): Eye-in-hand camera mounted on the gripper, showing both jaws and the target ahead/below the fingers. **NOTE: `wrist` left/right is FLIPPED relative to `overhead` (bread on the left `+Y` in `overhead` appears on the right in `wrist`) — NEVER use `wrist` left/right to decide `±Y`! Use `overhead` for `±Y`, `side` for `±X` and `Z`, and `wrist` for grasp contact confirmation.**
- `side` (`camera4`): Right-side oblique camera from the green-tray side. Use this view to judge height (`Z`) above the table and clearance over trays/objects.

ALWAYS call `robot.look('all')` (or `robot.look('all', grid=True)`) after moving so you inspect all three viewpoints (`overhead`, `wrist`, and `side`) together; do not skip `side`.
