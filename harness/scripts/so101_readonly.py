"""Read-only smoke check script for SO-101 backend (--check)."""
st = robot.state()
print("SO-101 state:", st)
tk = robot.task
print("SO-101 task:", tk)
res = robot.look("all", grid=True, note="read-only check")
print("Look result:", res)
dry = robot.ready(dry_run=True)
print("Ready dry-run:", dry)
