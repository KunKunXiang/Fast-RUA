## Cameras (No-VLA Mode: `overhead` + `side` ONLY)
- `overhead` (`camera1`): Fixed top-down camera covering the entire table, the white tray on the left (`+Y`), the green tray on the right (`-Y`), and the SO-101 arm base at the bottom center. Use this view for lateral `±Y` alignment (left = `+Y`, right = `-Y`) and confirming placement inside the tray.
- `side` (`camera4`): Right-side oblique camera from the green-tray side. Arm base is on the left (`-X`), forward is to the right (`+X`). Use this view for `±X` alignment, height `Z`, verifying BOTH open jaws are outside the bread before descending/closing, and confirming the bread is lifted in mid-air.
- Do NOT use `wrist` (`camera3`) in No-VLA mode — `robot.look('all')` automatically returns `overhead` and `side` only.
