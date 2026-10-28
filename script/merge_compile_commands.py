#!/usr/bin/env python3
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
commands = []
for build_dir in ("build-main", "build-client"):
    database = root / build_dir / "compile_commands.json"
    if database.exists():
        commands.extend(json.loads(database.read_text()))

if not commands:
    raise SystemExit("no compile_commands.json found in build-main or build-client")

output = root / "compile_commands.json"
output.write_text(json.dumps(commands, indent=2) + "\n")
print(f"wrote {len(commands)} entries to {output}")
