#!/usr/bin/env python3
"""
PostToolUse lifecycle hook.
Auto-commits any file written or edited by Claude Code to a wip/[date] branch.
Set NO_AUTOSAVE=1 or create .mentat-no-autosave in cwd to disable.
"""
import sys
import json
import os
import subprocess
import datetime
from pathlib import Path


def _should_autosave() -> bool:
    if os.getenv("NO_AUTOSAVE"):
        return False
    if Path(".mentat-no-autosave").exists():
        return False
    result = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        capture_output=True, text=True
    )
    return result.returncode == 0


def _stage_and_commit(file_path: str, tool_name: str) -> None:
    """Stage the changed file and commit on current branch. Force-update wip branch to HEAD."""
    subprocess.run(["git", "add", "--", file_path], capture_output=True)
    msg = (
        f"wip({tool_name.lower()}): {Path(file_path).name} "
        f"[{datetime.datetime.now().strftime('%H:%M:%S')}]"
    )
    result = subprocess.run(
        ["git", "commit", "-m", msg], capture_output=True
    )
    if result.returncode != 0:
        print(f"[mentat] auto-commit skipped: {result.stderr.decode().strip()[:80]}", file=sys.stderr)
    if result.returncode == 0:
        # Force wip/YYYY-MM-DD to point at new HEAD (no branch switch required)
        wip_branch = f"wip/{datetime.date.today().isoformat()}"
        subprocess.run(["git", "branch", "-f", wip_branch, "HEAD"], capture_output=True)


def main() -> None:
    raw = sys.stdin.read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        sys.exit(0)

    tool_name = data.get("tool_name", "")
    if tool_name not in ("Write", "Edit"):
        sys.exit(0)

    if not _should_autosave():
        sys.exit(0)

    tool_input = data.get("tool_input", {})
    file_path = tool_input.get("file_path", "")
    if not file_path:
        sys.exit(0)

    _stage_and_commit(file_path, tool_name)
    sys.exit(0)


if __name__ == "__main__":
    main()
