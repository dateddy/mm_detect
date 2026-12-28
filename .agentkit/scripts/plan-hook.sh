#!/usr/bin/env bash
# plan-hook.sh - Claude Code hook for ExitPlanMode and AskUserQuestion: thin wrapper for `plan.py hook` (JSON on stdin).
#   check (PreToolUse):  a plan that `pl check` blocks goes back to Claude before the user is asked to accept it
#   save  (PostToolUse): the accepted plan is kept in .agentkit/state/ for `pl apply`; its Approvals are recorded
#   answers (PostToolUse of AskUserQuestion): the options picked under the header "Approvals" are recorded for the guards
# The mode is read from the JSON; the argument only keeps the two settings entries apart.
#
# Exit-code convention (Claude Code hook): 0 = pass; 2 = stderr is fed back to Claude (PreToolUse: the plan is not shown).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=py.sh
. "$HERE/py.sh"
if ! ak_find_py; then
  echo "plan-hook.sh: python not found (tried python3, python, py -3); the agent-kit plan check needs it" >&2
  exit 2
fi
# shellcheck disable=SC2154  # ak_py and ak_py_args are set by ak_find_py in py.sh
exec "$ak_py" ${ak_py_args:+"$ak_py_args"} "$HERE/plan.py" hook
