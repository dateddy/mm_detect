#!/usr/bin/env python3
"""wave - run an applied plan with subagents: which steps go now, who does them, then check, commit and go on.

  wave.py show               the waves of the plan (changes nothing)
  wave.py next               start the next wave and print the subagents to spawn; prints a running wave again
  wave.py done               every subagent of the wave has reported: format, vf, one commit per step, tick, next wave
       --tests-ok "WHY"      tests were removed or weakened because the step's Contract already asked for it; WHY and the
                             list go into the final report
  wave.py review             write the plan and the branch's diff to one file for the reviewer; after the first time only what
       --all                 changed since the last (--all: everything again). Two reviews, then one confirming pass over the
                             last fixes, whose findings go into the report; after that it refuses
  wave.py finish             end the run: commits, notes, commits no review has seen, and what was put off for the user to decide
  wave.py stop               give up the running wave (keeps the files and the ticks)
       --trailer "K: V"      with next or done: a trailer for every commit of this run (e.g. Co-Authored-By)

Steps of one wave run at the same time in one work tree. A step waits for the steps in its `Needs:` line (without the line:
for every earlier step) and for every earlier step that lists one of its files, so a plan without `Needs:` runs step by step.
Waves before the last are checked with `vf --affected` (with the full `vf` when no test covers them), the last one with the full `vf`
(waves.check = "full": every one).

Config (.agentkit.json, block `waves`): max_parallel (4), check ("affected" | "full").
State: .agentkit/state/run.json, read by the guards (git is left to the main session) and by the Stop hook.
Exit: 0 OK, 1 BLOCK (says what to do next), 2 WARN (tests changed: see --tests-ok).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akcore as ak  # noqa: E402
import guard  # noqa: E402
import plan as pl  # noqa: E402
import verify  # noqa: E402

OK, BLOCK, WARN = 0, 1, 2
IMPLEMENTER, REVIEWER = "ak-implementer", "ak-reviewer"
MAX_FAIL_LINES = 45
MAX_ATTEMPTS = 3        # failed checks of one wave before the user has to decide: a loop that does not converge only burns tokens
MAX_FILE_DIFF = 40_000  # characters of one file's diff in the review file
MAX_REVIEWS = 2         # review, fix, review the fixes; the fixes of the last one get a confirming review that makes no new steps
MAX_NAMED = 10          # commits named in one line of the report
MAX_REVIEW = 400_000    # of all files together, about 100k tokens
SUBJECT_MAX = 72
REVIEW = Path(".agentkit") / "state" / "review.md"
LOCKS = re.compile(r"(^|/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|uv\.lock|poetry\.lock|Cargo\.lock|go\.sum)$|\.(ipynb|csv|jsonl|svg|min\.js)$")


class Stop(Exception):
    """A BLOCK with its message."""


class Run:
    """The plan, the task note and the state file of the current branch."""

    def __init__(self, applied: bool = True) -> None:
        """applied=False: a plan that is only written down will do (wv show)."""
        root = ak.repo_root()
        if root is None:
            raise Stop("not inside a git repository")
        self.root, self.cfg = root, ak.Cfg(root, warn=False)
        self.branch = ak.current_branch(root)
        if not self.branch:
            raise Stop("detached HEAD: switch to the task branch")
        if self.cfg.is_protected(self.branch):
            raise Stop(f"'{self.branch}' is a protected branch. Create the task branch first: git switch -c feat/short-name")
        tasks = self.cfg.notes_dir() / "tasks"
        self.plan_file, self.note_file = tasks / f"{ak.slug(self.branch)}.plan.md", tasks / f"{ak.slug(self.branch)}.md"
        if not self.plan_file.is_file():
            raise Stop(f"no applied plan for '{self.branch}'. Write it to {pl.rel(self.plan_file, root)}, then run pl apply")
        self.applied = self.note_file.is_file()
        if applied and not self.applied:
            raise Stop(f"no applied plan for '{self.branch}': {pl.rel(self.plan_file, root)} is there, run pl apply")
        self.plan = pl.parse(pl.read(self.plan_file))
        self.steps = {s["n"]: s for s in self.plan["steps"]}
        self.needs = pl.needs(self.plan["steps"])
        self.ticked = pl.ticked_steps(pl.read(self.note_file)) & set(self.steps) if self.applied else set()
        state = pl.load_json(root / guard.RUN_STATE)
        self.state = state if state.get("branch") == self.branch else {"branch": self.branch, "started": int(time.time())}

    # ---- state
    @property
    def running(self) -> list[int]:
        """The steps the subagents have. A step whose text the plan has changed since is not theirs any more: it starts again."""
        given = self.state.get("given") or {}
        return [n for n in self.state.get("running") or [] if n in self.steps and given.get(str(n)) == pl.digest(self.steps[n])]

    def save(self, **values) -> None:
        self.state.update(values, updated=int(time.time()))
        pl.write_state(self.root / guard.RUN_STATE, json.dumps(self.state, indent=1, ensure_ascii=False) + "\n")

    # ---- the plan
    def waves(self, done: set[int]) -> list[list[int]]:
        """The waves still to run, given the finished steps."""
        cap = self.cfg.get("waves.max_parallel", 4)
        cap = max(1, cap) if isinstance(cap, int) else 4
        done, out = set(done), []
        while len(done) < len(self.steps):
            ready = [n for n in sorted(self.steps) if n not in done and self.needs[n] <= done][:cap]
            out.append(ready)  # never empty: a step needs earlier ones only
            done |= set(ready)
        return out

    def files(self, n: int) -> list[str]:
        return [f for f, _ in pl.split_files(self.steps[n].get("Files", ""))]

    # ---- git
    def git(self, *args: str, stdin: str | None = None) -> tuple[int, str]:
        p = subprocess.run(["git", "-c", "core.quotepath=false", *args], cwd=self.root, input=stdin, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        return p.returncode, p.stdout

    def head(self) -> str:
        return self.git("rev-parse", "HEAD")[1].strip()

    def uncommitted(self) -> list[str]:
        """Changed and new files, without what the scope check ignores; the notes that are committed do count."""
        _, out = self.git("status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all")
        ignore = verify.default_ignores(self.cfg, str(self.cfg.verify("coverage_xml", ".agentkit/coverage.xml")))
        notes = pl.rel(self.cfg.notes_dir(), self.root)
        ours = {f"{notes}/decisions.md", f"{notes}/knowledge.md", "FAILURES.md"}
        return [p for p in (e[3:] for e in out.split("\0") if len(e) > 3) if p in ours or not verify.ignored(p, ignore)]

    def script(self, name: str, *args: str) -> tuple[int, str]:
        path = HERE / name if (HERE / name).is_file() else HERE.parent / "skills" / "keeping-notes" / "scripts" / name
        p = subprocess.run([sys.executable, str(path), *args], cwd=self.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=ak.CHILD_ENV)
        return p.returncode, p.stdout.strip()


def python_name() -> str:
    return "python" if shutil.which("python") or ak.IS_NT else "python3"


def step_command(r: Run, n: int) -> str:
    return f"{python_name()} {pl.rel(HERE, r.root)}/plan.py step {n}"


# ---------------------------------------------------------------- show, next
def cmd_show(a, r: Run) -> int:
    waves = r.waves(set())
    print(f"{len(r.steps)} steps in {len(waves)} waves: {r.plan['goal'][:90]}" + ("" if r.applied else "  (not applied yet: pl check, then pl apply)"))
    for i, w in enumerate(waves, 1):
        print(f"  wave {i}: " + " | ".join(f"[{'x' if n in r.ticked else ' '}] {n}. {r.steps[n]['title'][:50]}" for n in w))
    return OK


def announce(r: Run) -> None:
    now, left = r.running, len(r.waves(r.ticked | set(r.running)))
    many = len(now) > 1
    print(f"WAVE {r.state['wave']} · {len(now)} subagent{'s' if many else ''}{' at the same time' if many else ''} · {left} wave(s) after it")
    print(f"Spawn {'them all in ONE message' if many else 'it'} with exactly this prompt (the subagent reads its own step):")
    for n in now:
        agent = r.steps[n].get("Agent", "").strip().lower()
        print(f"- subagent_type {IMPLEMENTER}{f' · model {agent}' if agent and agent != 'inherit' else ''} · description \"Step {n}: "
              f"{r.steps[n]['title'][:40]}\" · prompt: Step {n} of the plan on branch {r.branch}. "
              f"Run `{step_command(r, n)}` and do exactly that step.{' Other subagents work in this tree on other files.' if many else ''}")
    print("When every one has reported: wv done")


def cmd_next(a, r: Run) -> int:
    if a.trailer:
        r.state["trailers"] = a.trailer
    if not r.running:
        waves = r.waves(r.ticked)
        if not waves:
            print(f"Every step is done. Next: {after_steps(r)}")
            return OK
        r.save(running=waves[0], given={str(n): pl.digest(r.steps[n]) for n in waves[0]}, wave=int(r.state.get("wave") or 0) + 1, attempts=0, base=r.head())
        mine = [f for n in waves[0] for f in r.files(n)]
        dirty = [f for f in r.uncommitted() if not verify.in_plan(f, mine)]
        if dirty:
            print(f"note: uncommitted before this wave: {', '.join(dirty[:5])}{' …' if len(dirty) > 5 else ''}. "
                  "They are committed with it when the scope check accepts them; otherwise commit or stash them now.")
    else:
        r.save()
    announce(r)
    return OK


# ---------------------------------------------------------------- done
def subject(r: Run, n: int) -> str:
    s = r.steps[n]
    if s.get("Commit"):
        return s["Commit"].split("\n")[0].strip()
    prefix = r.branch.split("/")[0]
    files = r.files(n)
    kind = "docs" if files and all(f.endswith((".md", ".rst")) for f in files) else \
        "test" if files and all(verify.TEST_PATH.search(f) for f in files) else \
        prefix if prefix in ("feat", "fix", "docs", "refactor", "perf", "test", "build", "ci", "chore", "style") else "feat"
    title = s["title"].rstrip(". ")
    text = f"{kind}: {title[:1].lower() + title[1:]}"
    return text if len(text) <= SUBJECT_MAX else text[:SUBJECT_MAX + 1].rsplit(" ", 1)[0]


def commit(r: Run, n: int, paths: list[str]) -> str:
    """One commit with exactly these paths; its short hash. The git hooks run as usual."""
    spec = ("--pathspec-from-file=-", "--pathspec-file-nul")
    listed = "\0".join(paths)
    rc, out = r.git("--literal-pathspecs", "add", "-A", *spec, stdin=listed)
    if rc == 0:
        body = [x for t in r.state.get("trailers") or [] for x in ("--trailer", t)]
        rc, out = r.git("--literal-pathspecs", "commit", "-q", "-m", subject(r, n), *body, *spec, stdin=listed)
    if rc != 0:
        raise Stop(f"the commit of step {n} was rejected (the checks passed). Fix the cause, then run wv done again:\n{out.strip()[-1500:]}")
    return r.git("rev-parse", "--short", "HEAD")[1].strip()


def report_failure(r: Run, out: str, wave_files: list[str]) -> int:
    before = [f for f in re.findall(r"^Out-of-plan file: (.+?)\. Log the reason", out, re.M) if f not in wave_files]
    if before and re.findall(r"^([a-z-]+) +FAIL\b", out, re.M) == ["scope"]:
        print("\n".join(out.splitlines()[-MAX_FAIL_LINES:]))
        print(f"\nBLOCK: not committed. No subagent did this: {', '.join(before[:4])} changed on the branch before the wave. Correct the plan as "
              "the lines above say (a missing `Base:`?), pl apply (finished steps stay ticked), then wv done again.")
        return BLOCK
    attempts = int(r.state.get("attempts") or 0) + 1
    r.save(attempts=attempts)
    lines = out.splitlines()
    print("\n".join(lines if len(lines) <= MAX_FAIL_LINES else [*lines[:12], f"… {len(lines) - MAX_FAIL_LINES} lines left out …", *lines[12 - MAX_FAIL_LINES:]]))
    text = out.replace("\\", "/")
    hit = [n for n in r.running if any(re.search(rf"(?<![\w-]){re.escape(Path(f).stem)}(?![\w-])", text) for f in r.files(n))] or r.running
    who = f"step {', '.join(map(str, hit))}"
    if attempts >= MAX_ATTEMPTS:
        print(f"\nBLOCK: this wave failed {attempts} times. Stop here: tell the user what fails, what was tried and what you suggest.")
    elif attempts == 1:
        print(f"\nBLOCK: not committed. Looks like {who}. Send that subagent the lines above (SendMessage: it still knows its step), then wv done.")
    else:
        print(f"\nBLOCK: failed again. Looks like {who}. Give the lines above to a new {IMPLEMENTER} with model opus and the step's prompt, "
              "then wv done. If the plan itself is wrong: fix the plan file, pl apply (finished steps stay ticked), wv next.")
    return BLOCK


def cmd_done(a, r: Run) -> int:
    if not r.running:
        raise Stop("no wave is running. Start one: wv next")
    if a.trailer:
        r.state["trailers"] = a.trailer
    r.save()  # the guards count a wave as abandoned when its file is old
    now = r.running
    changed = r.uncommitted()
    in_commits = ak.git_lines(["diff", "--name-only", f"{r.state.get('base')}..HEAD"], r.root)
    for n in now:
        if not any(verify.in_plan(f, r.files(n)) for f in [*changed, *in_commits]):
            raise Stop(f"step {n} changed none of its files ({', '.join(r.files(n)[:4])}). Its subagent is not finished; "
                       "if the step is not needed any more, take it out of the plan and run pl apply")
    for f in changed:
        if f.endswith(".py"):
            r.script("verify.py", "--edit", f)
    last = len(r.ticked | set(now)) == len(r.steps)
    full = last or str(r.cfg.get("waves.check", "affected")) == "full"
    since = ["--since", r.state["base"]] if r.state.get("base") else []  # a subagent may have committed: its test changes count too
    rc, out = r.script("verify.py", *since, *([] if full else ["--affected"]))
    if rc != 1 and not full and (verify.NO_AFFECTED in out or verify.NOT_NARROWED in out):
        full = True  # no test looked at this wave: a commit nobody checked costs more than one full run
        rc, out = r.script("verify.py", *since)
    notes = list(r.state.get("notes") or [])
    if rc == 1:
        return report_failure(r, out, [*changed, *in_commits])
    if rc == 2 and "NOTHING VERIFIED" in out:
        notes.append(f"wave {r.state['wave']}: no lint, type or test command ran, so nothing was verified")
    elif rc == 2:
        found = verify.test_changes(r.root, r.state.get("base") or "HEAD")  # all of them: vf prints the last few only
        if not a.tests_ok:
            print("\n".join(found))
            print("WARN: tests were removed or weakened; nothing is committed. Did the Contract of the step ask for it before the subagent started?\n"
                  "- yes: wv done --tests-ok \"<why>\" (the reason and the list go into the final report)\n"
                  "- no: send it back to the subagent of that step, then wv done")
            return WARN
        notes.append(f"tests changed ({a.tests_ok}): " + "; ".join(found))
    gap = re.search(r"NOT CHECKED: ([^(]+)\(", out)
    if gap and full:
        notes.append(f"not checked: {gap[1].strip()}")

    commits = []
    changed = r.uncommitted()  # again: the formatter may have changed files
    owner = {f: next((n for n in now if verify.in_plan(f, r.files(n))), now[-1]) for f in changed}
    for n in now:
        paths = [f for f in changed if owner[f] == n]
        if paths:
            commits.append(f"{commit(r, n, paths)} {subject(r, n)}")
    after = r.waves(r.ticked | set(now))
    upcoming = f"wv next (wave of step {', '.join(map(str, after[0]))})" if after else after_steps(r)
    args = [x for n in now for x in ("--check", str(n))]
    rc, text = r.script("notes.py", "task", *args, "--done", f"wave {r.state['wave']}: step {', '.join(map(str, now))}", "--next", upcoming)
    if rc:
        raise Stop(f"the steps are committed but could not be ticked: {text}")
    r.ticked |= set(now)
    r.save(running=[], attempts=0, notes=notes, checked=r.head() if full else "")
    print(f"vf {'PASS' if full else 'PASS (affected tests)'} · committed: " + ("; ".join(commits) or "nothing new (the subagent had committed)"))
    if after:
        return cmd_next(a, r)
    print(f"Every step is done and the full vf passed. Next: {after_steps(r)}")
    return OK


# ---------------------------------------------------------------- review, finish, stop
def review_base(r: Run) -> str:
    """The commit the branch's own work starts from: like the scope check, with the plan's `Base:` line."""
    base = r.cfg.base_ref()
    named = pl.base_line(r.plan_file)
    for ref in (named, f"origin/{named}") if named else ():
        if ak.git(["rev-parse", "--verify", "-q", f"{ref}^{{commit}}"], r.root)[0] == 0 \
                and ak.git(["merge-base", "--is-ancestor", ref, base], r.root)[0] != 0:
            base = ref
            break
    out = ak.git(["merge-base", base, "HEAD"], r.root)[1].strip() if base else ""
    if not out:
        raise Stop("no base branch found: set notes.base_branch in .agentkit.json")
    return out


def after_steps(r: Run) -> str:
    """What to run once every step is done."""
    rounds = int(r.state.get("reviews") or 0)
    if rounds > MAX_REVIEWS:
        return "wv finish (the confirming review is done)"
    if rounds and r.state.get("reviewed") == r.head():
        return "wv finish (the last review has seen every commit; first add what it found as new steps)"
    return "wv review (the confirming one: only the last fixes)" if rounds == MAX_REVIEWS else "wv review"


def not_reviewed(r: Run) -> str:
    """The commits of the branch that no review of this run was given; '' when there are none."""
    seen = str(r.state.get("reviewed") or "")
    why = "" if seen else "no review is on record for this run: "
    if seen and r.git("merge-base", "--is-ancestor", seen, "HEAD")[0] != 0:
        seen, why = "", "the history was rewritten after the last review: "
    new = ak.git_lines(["log", "--oneline", "--no-decorate", "HEAD", f"^{review_base(r)}", *([f"^{seen}"] if seen else [])], r.root)
    more = f"; and {len(new) - MAX_NAMED} more" if len(new) > MAX_NAMED else ""
    return f"{why}{len(new)} commit(s) no review has seen: {'; '.join(new[:MAX_NAMED])}{more}" if new else ""


def merge_line(r: Run) -> str:
    """Whether merge or push may be done: only an approval of this very session that has not expired says yes."""
    def wanted(grants: list[str]) -> list[str]:
        return list(dict.fromkeys(g for g in grants if g.startswith(("merge:", "push:"))))

    session, ask = os.environ.get("CLAUDE_CODE_SESSION_ID", "").strip(), "Merge or push only when the user asks for it."
    mine = wanted(guard.session_grants(str(r.root), session))
    if mine:
        return f"The user approved in this session: {', '.join(mine)}. That may be done now; any other merge or push only when the user asks for it."
    if not session and (r.root / guard.APPROVALS).is_file():
        return ask + " (There is an approvals file, but this command got no session id, so nothing in it is counted.)"
    return ask


def cmd_review(a, r: Run) -> int:
    rounds, seen = int(r.state.get("reviews") or 0), str(r.state.get("reviewed") or "")
    if rounds > MAX_REVIEWS:
        raise Stop("the confirming review was the last one of this run. What is still open goes into the final report, not into new steps. Next: wv finish")
    base, confirming = review_base(r), rounds == MAX_REVIEWS
    again = bool(seen and not a.all and r.git("merge-base", "--is-ancestor", seen, "HEAD")[0] == 0)
    if again:
        if seen == r.head():
            print("Nothing changed since the last review. Next: wv finish")
            return OK
        base = seen
    left = sorted(set(r.steps) - r.ticked)
    if confirming and left:  # there is only one: it has to see every fix
        raise Stop(f"step {', '.join(map(str, left))} is not done, and only one review is left. Next: wv next")
    names = [f for f in ak.git_lines(["diff", "--name-only", base], r.root) if not f.startswith((".agentkit/", ".claude/"))]
    room = MAX_REVIEW
    parts = [pl.read(r.plan_file).strip(), "", f"# Diff of {r.branch} against {base[:10]}"
             + (" (the fixes since the last review: attack these; the rest of the branch was reviewed)" if again else ""), "",
             ak.git(["diff", "--stat=120", base, "--", ".", ":(exclude).agentkit", ":(exclude).claude"], r.root)[1].strip() if names else "(no change)"]
    for f in names:
        text = "" if LOCKS.search(f) else ak.git(["diff", base, "--", f":(literal){f}"], r.root)[1]
        if text and room <= 0:
            parts.append(f"\n## {f}: not shown, the diff is too long; run: git diff {base[:10]} -- {f}")
        elif not text:
            parts.append(f"\n## {f}: generated or data, not shown")
        else:
            parts += ["", text if len(text) <= MAX_FILE_DIFF else text[:MAX_FILE_DIFF] + f"\n[cut: read {f} itself]"]
            room -= len(parts[-1])
    body = "\n".join(parts) + "\n"
    pl.write_state(r.root / REVIEW, body)
    pl.write(r.root / ".agentkit" / "tmp" / ".gitignore", "*\n")  # where the reviewer puts its scripts
    print(f"{REVIEW.as_posix()}: {len(names)} files, about {len(body) // 4000}k tokens")
    print(f"Spawn: subagent_type {REVIEWER} · description \"Review {r.branch}\" · prompt: Review branch {r.branch}. "
          f"The plan and the whole diff are in {REVIEW.as_posix()}.")
    r.save(reviews=rounds + 1, reviewed=r.head())
    if confirming:
        print("This is the confirming review of the last fixes. Its findings are no new steps: put them in the final report. Then wv finish")
    elif rounds + 1 == MAX_REVIEWS:
        print(f"This is review {rounds + 1}, the last one whose findings become steps: fix what loses data or gives wrong results (new steps, pl apply, "
              "wv next), then wv review once more to confirm those fixes. The rest goes into the report. Nothing to fix: wv finish")
    else:
        print("Findings: add them to the plan file as new steps (the test each one names under Tests:), pl apply, wv next. No findings: wv finish")
    return OK


def cmd_finish(a, r: Run) -> int:
    left = sorted(set(r.steps) - r.ticked)
    if left:
        raise Stop(f"step {', '.join(map(str, left))} is not done. Next: wv next")
    if r.state.get("checked") != r.head() or r.uncommitted():
        rc, out = r.script("verify.py")
        if rc == 1:
            print(out)
            raise Stop("the tree changed after the last full vf, and vf does not pass now")
        if rc:
            r.state.setdefault("notes", []).append("the last vf passed with a warning: " + " · ".join(x.strip() for x in out.splitlines()[-12:] if x.strip()))
    print(f"DONE {r.plan['goal']}\nbranch {r.branch}, vf PASS on the last commit")
    print("\n".join(ak.git_lines(["log", "--oneline", "--no-decorate", f"{review_base(r)}..HEAD"], r.root)[:40]))
    if r.uncommitted():
        print("uncommitted: " + ", ".join(r.uncommitted()[:8]))
    if r.plan["head"].get("Assumptions"):
        print(f"assumptions: {r.plan['head']['Assumptions']}")
    for x in r.state.get("notes") or []:
        print(f"TELL THE USER: {x}")
    unseen = not_reviewed(r)
    if unseen:
        print(f"TELL THE USER: {unseen}")
    deferred = r.root / guard.DEFERRED
    asked: dict[str, str] = {}
    for line in pl.read(deferred).splitlines() if deferred.is_file() else ():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("at", 0) >= int(r.state.get("started") or 0):
            asked[e.get("what", "")] = e.get("grant", "")
    if asked:
        print("PUT OFF for the user to decide (not done):")
        for what, grant in list(asked.items())[:12]:
            print(f"- {what}" + (f" [{grant}]" if grant else ""))
    deferred.unlink(missing_ok=True)
    rc, text = r.script("notes.py", "task", "--done", "auto run finished", "--next", "the user decides about the merge")
    if rc == 1:  # else a new session would start with the review again
        print(f"TELL THE USER: the task note was not updated: {text[:200]}")
    (r.root / guard.RUN_STATE).unlink(missing_ok=True)
    print(merge_line(r))
    if ak.git(["rev-parse", "--git-dir"], r.root)[1].strip() != ak.git(["rev-parse", "--git-common-dir"], r.root)[1].strip():
        print(f"TELL THE USER: this is a worktree. After the merge, from the main checkout: {python_name()} {pl.rel(HERE, r.root)}/worktree.py done {r.branch}")
    return OK


def cmd_stop(a, r: Run) -> int:
    was = r.running
    r.save(running=[])
    print(f"stopped: step {', '.join(map(str, was))} (files and ticks kept; stop its subagents too)" if was else "no wave was running")
    return OK


def main() -> int:
    ak.utf8_stdio()
    ap = argparse.ArgumentParser(prog="wave", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("show", "next", "done", "review", "finish", "stop"):
        s = sp.add_parser(name)
        if name in ("next", "done"):
            s.add_argument("--trailer", action="append", metavar="'K: V'")
        if name == "review":
            s.add_argument("--all", action="store_true")
        if name == "done":
            s.add_argument("--tests-ok", metavar="WHY")
    a = ap.parse_args()
    try:
        return {"show": cmd_show, "next": cmd_next, "done": cmd_done, "review": cmd_review, "finish": cmd_finish, "stop": cmd_stop}[a.cmd](a, Run(applied=a.cmd != "show"))
    except Stop as e:
        print(f"BLOCK: {e}")
        return BLOCK


if __name__ == "__main__":
    sys.exit(main())
