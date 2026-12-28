@AGENTS.md

## Claude Code extras
- Plan with `/model opusplan` + plan mode (Shift+Tab or `/plan`): Opus plans, Sonnet executes. With the guards installed, a plan that `pl check` blocks is sent back before the user sees it.
- `/btw <question>`: quick side question about what is already in context; not added to history, no tools.
- Longer side discussion: `/branch <name>`, then `/resume <task-session>` to return; record outcomes with `nt decide`.
