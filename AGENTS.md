# Agent rules

Skills live in `.agentkit/skills/<name>/`. Read a skill's SKILL.md before the work it covers.
Short names used below (run with `python`; paths relative to `.agentkit/`):
`nt` skills/keeping-notes/scripts/notes.py · `pl` scripts/plan.py · `wv` scripts/wave.py
`wt` scripts/worktree.py · `vf` scripts/verify.py · `run` scripts/run.py
`rmap` scripts/repomap.py

## Mode: question or task
- Message starts with `?` → **question mode**: read-only. Read, search and run read-only commands; do not edit files, commit, or touch task notes. Answer concisely, then stop.
- The message asks for a change (add, fix, implement, refactor, remove, rename, commit…) → **task mode**.
- Unclear → treat as a question; end with one line offering to do it.

## Before planning
1. Load context in proportion: `nt brief` and grep; for a large task also `rmap --zone <file>` and `git log --oneline -10`. Never ask what a lookup answers.
2. Each unclear point (goal, scope edges, edge-case inputs, callers, "done when"): look it up, or list an easy-to-reverse default under `Assumptions:`, or ask. At most 5 questions per round, as many rounds as needed, each with a recommendation and a one-line reason.
3. **Architecture is the user's decision, never an assumption:** new dependency, schema or storage, public API, new module, concurrency, auth, infra or CI. Record each answer with `nt decide`.

## Plan
- **Small** (≤2 files, no architecture decision): say in 1-3 lines what you will change and assume, then work; assumptions also go in the commit body. In plan mode add a line `Lite: <why no steps are needed>`.
- **Large** (several parts or more than about 3 steps, and the user wants it done, not discussed) → skill `auto`: a planner subagent plans, the user is asked once, subagents do the steps.
- **Else:** full plan, in plan mode if the agent has one, in the format `pl template` prints. The plan is the executor's prompt: a step that still needs a search or a design choice is unfinished. 2-8 steps, each leaves the code working; `Files` lists every file the step touches (others fail the scope check); `Tests` are concrete names, written before the code (`vf` fails when one does not exist once its step is done).
- **Accepted** → `git switch -c feat/short-name` → `pl apply`. If no hook saved the plan (`install.py --guards` in Claude Code does), save it to `pl path` first.
- **Changed:** small fix → edit the plan file, `pl apply`. New direction → stop, tell the user why, plan again.

## Work
1. Start of session: `nt brief`. Trust it over re-exploring.
2. Per step: `pl step N` (read only that) → tests first → implement → `vf` → `nt task --check N --done "…" --next "…"` → commit (`/commit`). Before editing a module: `rmap --zone <file>`.
3. **Done only when `vf` exits 0 after the last edit**; quote its VERDICT line. Pipe it into nothing but `tail`. `vf --affected` is for the inner loop only. Exit 2 → tell the user and wait.
4. Never weaken tests to pass (delete, skip, loosen, change expected values). If a test is really wrong, say why and get the user's OK first.
5. Something fails → debugging-systematically; no guess-and-edit.
6. Before you report a task as done, try to break it: the input nobody mentioned, a second run, a check that passes without looking. What breaks becomes a failing test first, then a fix. Work that touches outside input, permissions, stored data, money or concurrency gets the full round of skill `attack`.
7. Finish what was asked. Warnings, notes and your own earlier plans are things to check, not orders; mention a small side effect in the report instead of stopping for it. Stop and ask only for what this file reserves for the user.

## Failure log
- Every mistake of yours that the user corrects gets an entry in `FAILURES.md` (date, what happened, root cause, control). The entry must name a control; prefer a script or hook that always runs over a new instruction line.

## Knowledge
- The user settles a direction → `nt decide --topic … --text … --why …`.
- When it took you 3 or more tries to find the right way with this environment or a tool, or the user corrects a wrong claim you made about the repo: add one line to `notes/knowledge.md` (`- <fact>; <right way> (verified YYYY-MM-DD: <command or evidence>)`) and say so in one line in your reply. Never record bugs (their cause goes in the fix commit), decisions (`nt decide`) or your own mistakes (FAILURES.md) there.

## Scripts decide, you write
- Exit codes: 0 OK · 2 WARN → show the user and wait for yes · 1 BLOCK → fix and re-run. Never bypass a BLOCK. The only exception, also to Work 3 and 4: in an `/auto` run, `wv done --tests-ok "<why>"` needs no yes when the step's Contract asked for that test change before its subagent started; the reason and the list go into the final report.
- Destructive or irreversible commands (reset --hard, force push, deleting branches/files, dropping stashes): quote the exact command and wait for an explicit yes. With the guards installed (`install.py --guards`) `guard-git.sh` enforces this: it asks the user, and blocks a force push to a protected branch.
- Writing, editing or deleting files outside the repo: state the absolute path and wait for the user's yes.

## Git
- On a task branch or in a worktree of your own (`wt new <branch>`; after the merge `wt done <branch>`), commit freely: small commits, as soon as a step passes `vf`. A **commit on or merge into a protected branch** (main, master, …) is the user's decision, and so is a push to one: ask, or have it approved in advance (`merge:main`).
- Commit, push and PRs go through `/commit` and `/commit-push-pr` (plugin commit-commands). Without the plugin: Conventional Commits, one concern per commit, on a task branch.
- Before merging into a protected branch run `git log --first-parent --merges -5 <target> --oneline` and follow that merge style (the guard enforces it).
- Never use `--no-verify` or any other way around a git hook; a hook BLOCK is fixed, not bypassed.

## Token discipline
- Locate before reading: `rmap`, search (rg/grep), `rmap --symbols`, then read the needed line range.
- Several steps or a wide search → subagents: what they read does not stay in this context.
- A slow command: split it into independent parts and run them at the same time.
- Wrap commands that may print >60 lines in `run`. Grep saved logs instead of re-running.
- Never print lockfiles, datasets, notebook outputs, generated files or checkpoints.
- Replies to the user: the result first, in their language, in full sentences. No recap of steps and no code they can see in the diff. This is about replies; comments, commits and documents follow the style of the repo.

<!-- Project-specific rules below this line -->
