#!/usr/bin/env bash
# PreToolUse hook for the Bash tool. Blocks `git push` commands so they
# require explicit user authorization per the push policy in CLAUDE.md.
#
# Hook contract: receives the tool call as JSON on stdin. Exit code 2 BLOCKS
# the tool call and surfaces stderr to Claude. Exit code 0 allows it.
#
# Disable temporarily by setting CLAUDE_AUTHORIZED_PUSH=1 in the environment
# (escape hatch for genuine batch operations).

set -euo pipefail

input="$(cat)"

command="$(printf '%s' "$input" | python3 -c '
import sys, json
try:
    print(json.load(sys.stdin).get("tool_input", {}).get("command", ""))
except Exception:
    pass
' 2>/dev/null || true)"

if [[ -z "$command" ]]; then
  exit 0
fi

# Bypass: if the command itself contains `CLAUDE_AUTHORIZED_PUSH=1`, allow it.
# This works because the user can authorize a push by prefixing the command —
# the env var on the inner command is visible in the command STRING we inspect,
# even though it's not in the hook process's own environment.
if [[ "$command" == *"CLAUDE_AUTHORIZED_PUSH=1"* ]]; then
  exit 0
fi

# Match `git push` (start-of-string or after a separator), with any args
if [[ "$command" =~ (^|[[:space:]\;\|\&])git[[:space:]]+push([[:space:]]|$) ]]; then
  cat >&2 <<'EOF'
BLOCKED: `git push` requires explicit user authorization.

Per repo push policy (CLAUDE.md → Team Context → Push policy):
  - Commit locally per logical unit of work
  - Push only at session boundaries, before opening a PR, when CI is
    broken on origin, or when the user explicitly says "push"
  - Don't pair `main` syncs with every push — they're separate actions

If the user just authorized this push, confirm it in chat first. Otherwise
batch the work and push later. Set CLAUDE_AUTHORIZED_PUSH=1 inline to
bypass for a single command (e.g. `CLAUDE_AUTHORIZED_PUSH=1 git push ...`).
EOF
  exit 2
fi

exit 0
