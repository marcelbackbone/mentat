#!/usr/bin/env bash
set -euo pipefail

MENTAT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SETTINGS="$HOME/.claude/settings.json"
MENTAT_LINK="$HOME/.claude/mentat"

echo "Installing Mentat from $MENTAT_DIR"

# 1. Create symlink ~/.claude/mentat → project root
if [ -L "$MENTAT_LINK" ]; then
    rm "$MENTAT_LINK"
fi
ln -s "$MENTAT_DIR" "$MENTAT_LINK"
echo "  Symlink: $MENTAT_LINK → $MENTAT_DIR"

# 2. Update ~/.claude/settings.json with hook entries
python3 - <<'PYEOF'
import json, sys
from pathlib import Path

settings_path = Path.home() / ".claude" / "settings.json"
data = json.loads(settings_path.read_text()) if settings_path.exists() else {}

mentat = str(Path.home() / ".claude" / "mentat")

def make_hook(script):
    return {"hooks": [{"type": "command", "command": f"python3 {mentat}/{script}"}]}

def make_matcher_hook(matcher, script):
    return {"matcher": matcher, "hooks": [{"type": "command", "command": f"python3 {mentat}/{script}"}]}

def hook_already_present(hook_list, script):
    """Check if a hook for this script is already registered."""
    for entry in hook_list:
        for h in entry.get("hooks", []):
            if script in h.get("command", ""):
                return True
    return False

hooks = data.setdefault("hooks", {})

# UserPromptSubmit — replace entirely (only one router allowed)
prompt_hook = make_hook("hooks/user_prompt_submit.py")
hooks["UserPromptSubmit"] = [prompt_hook]

# Stop — append if not already present
stop_list = hooks.get("Stop", [])
if not hook_already_present(stop_list, "lifecycle/stop.py"):
    stop_list.append(make_hook("lifecycle/stop.py"))
hooks["Stop"] = stop_list

# PostToolUse — append matcher hook if not already present
post_list = hooks.get("PostToolUse", [])
if not hook_already_present(post_list, "lifecycle/post_tool.py"):
    post_list.append(make_matcher_hook("Write|Edit", "lifecycle/post_tool.py"))
hooks["PostToolUse"] = post_list

# SessionStart — append if not already present
start_list = hooks.get("SessionStart", [])
if not hook_already_present(start_list, "lifecycle/start.py"):
    start_list.append(make_hook("lifecycle/start.py"))
hooks["SessionStart"] = start_list

settings_path.write_text(json.dumps(data, indent=2))
print("  settings.json updated")
PYEOF

echo ""
echo "Running health check..."
python3 "$MENTAT_DIR/health.py" || true

echo ""
echo "Mentat installed. Restart Claude Code to activate hooks."
