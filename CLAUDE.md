@AGENTS.md

## Claude Code extras
- `/attack [what]`: tries to break the branch or a part of it, and turns every hole into a test and a fix.
- `/auto <big task>`: plans (Opus), asks you once, then runs subagents in parallel or in order, checks and commits. This session only coordinates, so `/model sonnet` is enough for it. A long run: start it in a fresh session (`/clear`).
- Plan by hand with `/model opusplan` + plan mode (Shift+Tab or `/plan`): Opus plans, Sonnet executes. With the guards installed, a plan that `pl check` blocks is sent back before the user sees it.
- `/btw <question>`: quick side question about what is already in context; not added to history, no tools.
- Longer side discussion: `/branch <name>`, then `/resume <task-session>` to return; record outcomes with `nt decide`.
