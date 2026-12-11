"""Resolve Phase II assets using the same DRIFT_CONFIG as the frozen panel."""

from common import HERE, resolve, spec

output = HERE / "phase2"
output.mkdir(exist_ok=True)
panel_file = HERE / "panel.json"
checkpoints = {0: resolve(spec["base"])}
for item in [*spec.get("earlier", []), *spec["checkpoints"].values()]:
    checkpoints[int(item["step"])] = resolve(item["path"])
for step, path in spec["phase2"]["later"].items():
    checkpoints[int(step)] = resolve(path)
missing = {150, 200, 250, 300} - checkpoints.keys()
if missing:
    raise ValueError(f"Missing Phase II checkpoints for steps {sorted(missing)}")
