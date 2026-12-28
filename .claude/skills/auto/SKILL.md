---
name: auto
description: Carries one large task from a single request to a finished, checked and committed branch. A planner subagent writes the plan, everything that needs the user is asked once at the start, then subagents do the steps, in parallel where they are independent and one after another where they are not. Use when the user types /auto, or gives a large task (several files or parts, a feature, a migration, "build the whole …") and expects it to be done without being asked in between.
argument-hint: <the whole task>
---

# Auto run

You coordinate; subagents read, write and review. Your context is the most expensive one in the run, because every turn pays for all of it again. So do not read source files, diffs or logs yourself, and do not repeat what a subagent reported.
`pl`, `wv`, `wt`, `vf` and `nt` are the short names in AGENTS.md. A small task (2 files or fewer, no architecture decision) does not need this: just do it.

Before you start, say in one or two sentences what you are about to do. After that a short line when a wave starts or the plan changes is enough.

## 1. Prepare
1. If uncommitted changes are there that the task does not cover, tell the user in one line; leave them alone.
2. The user wants a worktree, or another session is at work in this folder → `wt new <type>/<short-name>`, pass on its NEXT line and stop: the run starts in a session opened there.
   On a protected branch: `git switch -c <type>/<short-name>`. On a task branch that has a plan with open steps: go on with it at 3.
3. Spawn `ak-planner` with the user's request word for word, plus what the user has already decided in this conversation. Nothing else: it reads the repo itself.

## 2. Ask once
This is the only stop of the run. Put every `DECIDE:` line and every `APPROVALS:` token of the planner into **one** AskUserQuestion call:
- decisions: one question each, the recommendation first
- approvals: one question with the header exactly `Approvals` and multiSelect on. Each option's label is the token alone (`push:main`); its description says what it allows and why. The guards read the picked labels.

Nothing to decide and nothing to approve → do not ask; go on. More than 4 questions → a second call right after it. Without that tool, ask in one message and wait.
Record each decision with `nt decide`. If an answer differs from the recommendation, send it to the same planner (SendMessage) to change the plan. Show the user the list of steps in a few lines, then go on without waiting.

## 3. Run
1. `pl apply`, then `wv next`. It prints which subagents to start. Start all of them in **one message**, with the prompt as printed.
2. Wait until every one has reported. Do not poll, and do not do their work meanwhile.
3. `wv done` (Bash timeout 600000). It formats, checks, commits each step, ticks it and prints the next wave. Do the same with that one until it says that every step is done.

| What happens | Do |
|---|---|
| `wv done` BLOCKs | what its last line says. The third failure of a wave goes to the user |
| exit 2, tests changed | read the listed lines. The step's Contract asked for every one of them before its subagent started → `--tests-ok "<why>"`, the one exit 2 that needs no yes from the user; the reason and the list go into the final report. Otherwise back to the subagent; never change the Contract to fit |
| a subagent reports `BLOCKED` | plan wrong → fix the plan file, `pl apply` (finished steps stay ticked), `wv next`. Anything else → answer it with SendMessage |
| a guard refused something | skip it; `wv finish` lists it for the user. Nothing else waits for it |
| a new architecture decision turns up | finish the steps that do not depend on it, then ask |

## 4. Attack, fix, hand over
1. `wv review`, then start `ak-reviewer` with the printed prompt. It tries to break the branch and reproduces what it finds.
2. Findings become new steps at the end of the plan, independent ones side by side. Copy the finding into `Contract` and the test it names into `Tests`: the implementer writes that test first, sees it fail, then fixes the cause. `pl apply`, `wv next`, `wv done`.
3. After fixes, `wv review` once more: it prints only what changed since the last review. Two rounds of fixes are the limit. If the second one led to fixes, a last `wv review` confirms only those: its findings are no new steps, they go into the report. After it `wv review` refuses; no fixes, no confirming review.
4. `wv finish`. Then report, 15 lines or fewer: what works now and how to try it, the VERDICT, what the attack found and which tests hold it now, every `TELL THE USER` line (with the commits no review has seen, and changed tests with reason and list), what was put off, and the assumptions the user may want to change. The branch stays as it is: merging into a protected branch and pushing are the user's decision, unless they asked for it or the last lines of `wv finish` name an approval for it.

A new session goes on with `nt brief`, then `wv next`.
