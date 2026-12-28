#!/usr/bin/env python3
"""plan - the plan file as a contract: written in plan mode, checked by rules, read by verify.py (scope).

  plan.py template [--goal G] [--steps N]   print a plan skeleton
  plan.py path                              where the current branch's plan lives
  plan.py check [FILE]                      validate (default FILE = the current branch's plan)
  plan.py apply [FILE]                      check, then load the steps into the branch's task note; without FILE it
                                            takes the plan the hook saved on acceptance, when that is the newer one
  plan.py step N [FILE]                     print only step N (+ constraints) for the executor
  plan.py hook                              Claude Code hook for the ExitPlanMode tool (JSON on stdin), below

Plan file format (markdown; other headings and prose are allowed and ignored):
  # Plan: <goal>
  Constraints: <...>          Done when: <...>          Out of scope: <...>
  Decisions: D-3a7f, D-91c2   (optional; ids must exist in notes/decisions.md)
  Base: feat/parent           (optional; the unmerged branch this one builds on: the scope check compares with it)
  ### Step 1: <step title>
  - Files: src/a.py, tests/test_a.py (new)
  - Contract: <signatures, input/output, invariants; may span lines>
  - Tests: test_a_ok, test_a_empty      (written before the code: the definition of done)
  - Out of scope: <what must not be touched>
  - Verify: <command that proves the step>      (optional)

hook, PreToolUse:  a plan with steps that `check` BLOCKs is sent back to Claude (exit 2) before the user is asked to
                   accept it; WARNs are shown to the user. A plan without steps passes only with a `Lite: <reason>` line.
hook, PostToolUse: the accepted plan is saved to .agentkit/state/accepted-plan.md for `plan.py apply`.

Exit: 0 OK, 1 BLOCK, 2 WARN. hook: 0 pass, 2 sent back to Claude.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import akcore as ak  # noqa: E402

OK, BLOCK, WARN = 0, 1, 2
HEAD_FIELDS = ("Constraints", "Done when", "Out of scope", "Decisions", "Base")
STEP_FIELDS = ("Files", "Contract", "Tests", "Out of scope", "Verify")
OPTIONAL = ("Verify",)
STEP_LINE = re.compile(r"^###\s+Step\s+(\d+)\s*:\s*(.*)$")
FIELD_LINE = re.compile(r"^(?:-\s+)?(" + "|".join(dict.fromkeys(HEAD_FIELDS + STEP_FIELDS)) + r"):\s*(.*)$")
NEW_MARK = re.compile(r"\s*\((?:new|mới)\)\s*$", re.I)
NO_TESTS = re.compile(r"(none|n/?a|-|—|không)", re.I)
MANUAL = re.compile(r"\b(manual(ly)?|visually|by hand|eyeball|thủ công|xem bằng mắt)\b", re.I)
# template placeholders look like "<step title>" (contain a space); generics do not (List<int>) or follow a name (Map<string, number>)
PLACEHOLDER = re.compile(r"\b(TODO|TBD|FIXME|XXX)\b|\?\?\?|(?<![A-Za-z0-9])<[a-z][^<>\n]*\s[^<>\n]*>")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
LITE = re.compile(r"^[\s>*_-]*Lite[*_]*:[*_ \t]*([^\s<].*)$", re.M)
MAX_STEPS_WARN = 8  # beyond this a plan is better split into separate tasks/branches
ACCEPTED = Path(".agentkit") / "state" / "accepted-plan.md"
# must match keeping-notes/scripts/notes.py: D-<4 hex>, or an old sequential D-001
DEC_HEADER = re.compile(r"^## (D-(?:[0-9a-f]{4}|\d{3,})) · ")
DEC_ID = re.compile(r"\bD-(?:[0-9a-f]{4}|\d{3,})\b")


# ---------------------------------------------------------------- the plan file
def read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace").replace("\r", "")


def write(p: Path, text: str) -> None:
    """LF on every OS (Path.write_text has no newline argument before Python 3.10)."""
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode("utf-8"))


def fence_end(lines: list[str], i: int, opening: str) -> int:
    """Index of the line that closes the code block `opening` (the text that starts on line i) opens, or i when it opens none.
    A block that is never closed, or that would swallow the next step, is not a block: its text is read as usual."""
    m = FENCE.match(opening)
    if not m:
        return i
    close = re.compile(rf"^\s*{re.escape(m[1][0])}{{{len(m[1])},}}\s*$")
    for j in range(i + 1, len(lines)):
        if close.match(lines[j]):
            return j
        if STEP_LINE.match(lines[j]):
            break
    return i


def parse(text: str) -> dict:
    """{"goal", "head": {field: value}, "steps": [{"n", "title", <field>: value}]}; a repeated field replaces the earlier one.
    A code block inside a field belongs to that field as it is: a `# comment` in it is not a heading."""
    plan: dict = {"goal": "", "head": {}, "steps": []}
    cur: dict | None = None  # the step being read, None = the head
    field = ""  # the field a continuation line belongs to
    lines = [x.rstrip() for x in text.replace("\r", "").split("\n")]
    end = -1  # last line of the code block being read
    for i, line in enumerate(lines):
        tgt = plan["head"] if cur is None else cur
        if i <= end:
            tgt[field] += "\n" + line
            continue
        m = STEP_LINE.match(line)
        if line.startswith("# Plan:"):
            plan["goal"] = line[7:].strip()
        elif m:
            cur, field = {"n": int(m[1]), "title": m[2].strip()}, ""
            plan["steps"].append(cur)
        elif line.startswith("#"):  # any other heading ends the current step
            cur, field = None, ""
        elif FIELD_LINE.match(line):
            key, val = FIELD_LINE.match(line).groups()
            if key in (HEAD_FIELDS if cur is None else STEP_FIELDS):
                tgt[key] = val.strip()
                field = key
                end = fence_end(lines, i, val)
        elif field and line.strip():  # continuation line
            end = fence_end(lines, i, line)
            tgt[field] = (tgt[field] + "\n" + (line if end > i else line.strip())).strip()
    return plan


def split_files(s: str) -> list[tuple[str, bool]]:
    """[(path, marked new)] of a Files value: separated by commas or lines, backticks and a trailing (new) removed."""
    out = []
    for part in re.split(r"[,\n]", s.replace("`", "")):
        path = NEW_MARK.sub("", part).strip()
        if path:
            out.append((path, bool(NEW_MARK.search(part))))
    return out


def active_step(note_text: str) -> int:
    """First unchecked item of the task note's `## Plan` checklist, else the last item, else 0."""
    sec, last = "", 0
    for line in note_text.replace("\r", "").split("\n"):
        if line.startswith("## "):
            sec = line[3:].strip().lower()
            continue
        m = re.match(r"^- \[([ x])\] (\d+)\.", line) if sec == "plan" else None
        if m:
            last = int(m[2])
            if m[1] == " ":
                return last
    return last


def planned_files(plan: Path, note: Path) -> tuple[list[str], str]:
    """(files of steps 1..active, ""), or ([], why it cannot be told). Used by the scope stage of verify.py."""
    if not plan.is_file():
        return [], f"no plan at {plan.as_posix()}. Accept a plan, then run pl apply."
    if not note.is_file():
        return [], f"no task note at {note.as_posix()}, so the active step is unknown. Run pl apply."
    active = active_step(read(note))
    if not active:
        return [], f"task note {note.as_posix()} has no plan checklist. Run pl apply."
    steps = {s["n"]: s for s in parse(read(plan))["steps"]}
    files: list[str] = []
    for n in range(1, active + 1):
        if n not in steps:
            return [], f"step {n} not found in the plan"
        if "Files" not in steps[n]:
            return [], f'step {n} has no "Files" field'
        files += [f for f, _ in split_files(steps[n]["Files"]) if f not in files]
    return files, ""


def base_line(plan: Path) -> str:
    """The branch named by the plan's `Base:` line, or "". Used by the scope stage of verify.py."""
    return parse(read(plan))["head"].get("Base", "").strip().strip("`") if plan.is_file() else ""


# ---------------------------------------------------------------- where things live
def root() -> Path:
    return ak.repo_root() or Path.cwd()


def notes_dir(r: Path) -> Path:
    return ak.Cfg(r, warn=False).notes_dir()


def default_path(r: Path) -> Path | None:
    b = ak.current_branch(r)
    return notes_dir(r) / "tasks" / f"{ak.slug(b)}.plan.md" if b else None


def rel(p: Path, r: Path) -> str:
    try:
        return p.relative_to(r).as_posix()
    except ValueError:
        return p.as_posix()


def load_decisions(path: Path) -> dict[str, str | None]:
    """decision id -> id of the entry that supersedes it (None if still active)."""
    out: dict[str, str | None] = {}
    sup: dict[str, str] = {}
    cur = None
    for line in read(path).split("\n") if path.exists() else ():
        m = DEC_HEADER.match(line)
        if m:
            cur = m[1]
            out[cur] = None
        elif cur and line.startswith("Supersedes: "):
            sup[line[12:].strip()] = cur
    for old, new in sup.items():
        if old in out:
            while new in sup:  # follow the chain to the live replacement
                new = sup[new]
            out[old] = new
    return out


# ---------------------------------------------------------------- check
def deleted_on_branch(fp: str, r: Path) -> bool:
    """A path that is gone because this branch's work removed it (not committed yet, or in a commit since the base branch)."""
    if ak.git(["cat-file", "-e", f"HEAD:{fp}"], r)[0] == 0:
        return True
    base = ak.Cfg(r, warn=False).base_ref()
    return bool(base and ak.git_lines(["log", "-1", "--format=%h", "--no-renames", "--diff-filter=D", f"{base}..HEAD",
                                       "--", f":(literal){fp}"], r))


def check_text(text: str, r: Path) -> tuple[list[str], list[str], dict]:
    """(BLOCK messages, WARN messages, parsed plan)."""
    plan = parse(text)
    head, steps = plan["head"], plan["steps"]
    errs, warns = [], []
    if not plan["goal"]:
        errs.append("missing '# Plan: <goal>' header")
    if not head.get("Done when"):
        warns.append("no 'Done when:' for the whole task — how will the user know it is finished?")
    dec_file = notes_dir(r) / "decisions.md"
    ids = list(dict.fromkeys(DEC_ID.findall(head.get("Decisions", ""))))
    known = load_decisions(dec_file) if ids else {}
    for i in ids:
        if i not in known:
            errs.append(f"decision {i} not found in {rel(dec_file, r)}")
        elif known[i]:
            warns.append(f"{i} is superseded by {known[i]} — reference {known[i]} instead")
    base = head.get("Base", "").strip().strip("`")
    if base and all(ak.git(["rev-parse", "--verify", "-q", f"{x}^{{commit}}"], r)[0] for x in (base, f"origin/{base}")):
        warns.append(f"Base: '{base}' is not a branch here — the scope check will compare with the base branch")
    if not steps:
        errs.append("no steps ('### Step 1: <title>')")
    if len(steps) > MAX_STEPS_WARN:
        warns.append(f"{len(steps)} steps — consider splitting into smaller tasks/branches")
    spots = [("goal", plan["goal"]), *head.items()]
    made: set[str] = set()  # files an earlier step creates
    for i, s in enumerate(steps, 1):
        tag = f"step {s['n']}"
        if s["n"] != i:
            errs.append(f"{tag}: numbering must be 1..N in order (expected {i})")
        if not s["title"]:
            errs.append(f"{tag}: missing title")
        errs += [f"{tag}: missing '{f}:'" for f in STEP_FIELDS if f not in OPTIONAL and not s.get(f)]
        if NO_TESTS.fullmatch(s.get("Tests", "")):
            warns.append(f"{tag}: no tests — name the tests that define done, or say in Contract why none apply")
        files = split_files(s.get("Files", ""))
        for fp, new in files:
            if any(c in fp for c in "*?"):
                warns.append(f"{tag}: glob '{fp}' — list concrete files so the executor does not search")
            elif not new and fp not in made and not (r / fp).exists() and not deleted_on_branch(fp, r):
                errs.append(f"{tag}: '{fp}' does not exist — fix the path or mark it '(new)'")
        made |= {fp for fp, new in files if new}
        if MANUAL.search(s.get("Verify", "")):
            warns.append(f"{tag}: manual verification — prefer a command (test, script, curl)")
        spots += [(f"{tag} {k}", s[k]) for k in ("title", *STEP_FIELDS) if s.get(k)]
    for where, value in spots:  # the contract's fields only: prose around them may mention a TODO
        m = PLACEHOLDER.search(value)
        if m:
            errs.append(f"{where}: unresolved placeholder: {m[0][:70]}")
    return errs, warns, plan


def check_plan(path: Path, r: Path) -> tuple[int, dict | None]:
    if not path.exists():
        print(f"BLOCK: plan file not found: {path}. Write it there (plan.py path), then re-run.")
        return BLOCK, None
    errs, warns, plan = check_text(read(path), r)
    for e in errs:
        print("BLOCK:", e)
    for w in warns:
        print("WARN:", w)
    if errs:
        return BLOCK, plan
    print(f"OK: {len(plan['steps'])} step(s), goal: {plan['goal'][:70]}" if not warns else "OK with warnings")
    return (WARN if warns else OK), plan


# ---------------------------------------------------------------- commands
def template(goal: str = "", steps: int = 1) -> str:
    out = [f"# Plan: {goal or '<one-line outcome>'}", "Constraints: <what must not change / required tech>",
           "Done when: <observable result for the whole task>", "Out of scope: <deferred work>", ""]
    for i in range(1, max(1, steps) + 1):
        out += [f"### Step {i}: <step title>", "- Files: <path>, <path> (new)",
                "- Contract: <signatures, input/output, invariants>",
                "- Tests: <test_name>, <test_name>",
                "- Out of scope: <what must not be touched>",
                "- Verify: <command, e.g. python -m pytest tests/test_x.py -q>", ""]
    return "\n".join(out).rstrip()


def cmd_template(a, r):
    print(template(a.goal, a.steps))
    return OK


def no_branch() -> int:
    print("BLOCK: detached HEAD — create the task branch first")
    return BLOCK


def cmd_path(a, r):
    p = default_path(r)
    if not p:
        return no_branch()
    print(rel(p, r))
    return OK


def cmd_check(a, r):
    path = Path(a.file).resolve() if a.file else default_path(r)
    return check_plan(path, r)[0] if path else no_branch()


def cmd_apply(a, r):
    dst = default_path(r)
    path = Path(a.file).resolve() if a.file else dst
    if not path:
        return no_branch()
    acc = r / ACCEPTED
    take = not a.file and acc.is_file() and (not dst.exists() or acc.stat().st_mtime >= dst.stat().st_mtime)
    if take:
        branch = ak.current_branch(r)
        if ak.Cfg(r, warn=False).is_protected(branch):
            print(f"BLOCK: '{branch}' is a protected branch — create the task branch first: git switch -c feat/short-name")
            return BLOCK
        path = acc
    code, plan = check_plan(path, r)
    if code == BLOCK:
        if take:
            print(f"The accepted plan is {rel(acc, r)}: fix it there, tell the user what changed, then re-run pl apply.")
        return BLOCK
    if take:
        write(dst, read(acc))
        acc.unlink()
        print(f"plan saved to {rel(dst, r)}")
    # the same layout in the kit (scripts/ next to skills/) and in a project (.agentkit/scripts, .agentkit/skills)
    notes = Path(__file__).resolve().parents[1] / "skills" / "keeping-notes" / "scripts" / "notes.py"
    args = ["task", "--goal", plan["goal"], "--reset-plan"]
    for s in plan["steps"]:
        args += ["--plan", s["title"]]
    args += ["--next", f"step 1: {plan['steps'][0]['title']} (plan.py step 1)"]
    if not notes.exists():
        print(f"BLOCK: {notes} not found; run install.py again")
        return BLOCK
    p = subprocess.run([sys.executable, str(notes), *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=ak.CHILD_ENV, cwd=r)
    print(p.stdout.strip() or p.stderr.strip())
    return code if p.returncode == 0 else p.returncode


def cmd_step(a, r):
    path = Path(a.file).resolve() if a.file else default_path(r)
    if not path or not path.exists():
        print(f"BLOCK: plan file not found: {path}")
        return BLOCK
    plan = parse(read(path))
    s = next((x for x in plan["steps"] if x["n"] == a.n), None)
    if not s:
        print(f"BLOCK: step {a.n} not found (1..{len(plan['steps'])})")
        return BLOCK
    print(f"STEP {s['n']}/{len(plan['steps'])}: {s['title']}   (task: {plan['goal']})")
    for k in ("Constraints", "Out of scope", "Decisions"):
        if plan["head"].get(k):
            print(f"{'Task out of scope' if k == 'Out of scope' else k}: {plan['head'][k]}")
    for f in STEP_FIELDS:
        if s.get(f) or f not in OPTIONAL:
            print(f"{f}: {s.get(f, '')}")
    return OK


# ---------------------------------------------------------------- Claude Code hook (ExitPlanMode)
def as_dict(v) -> dict:
    return v if isinstance(v, dict) else {}


def hook_plan(src: dict, path_key: str) -> str:
    """The plan text of a tool_input / tool_response, or of the plan file it names."""
    if isinstance(src.get("plan"), str) and src["plan"].strip():
        return src["plan"]
    f = src.get(path_key)
    p = Path(ak.native_path(f)) if isinstance(f, str) and f else None
    return read(p) if p and p.is_file() else ""


def hook_pre(text: str, r: Path) -> int:
    if not parse(text)["steps"]:
        if LITE.search(text):
            return OK
        print("agent-kit: this plan has no steps the scripts can check. Do one of these, then present the plan again:\n"
              "- a small change (2 files or fewer, no architecture decision): add a line `Lite: <why no steps are needed>`\n"
              "- anything else: write it in this format (other headings and prose are fine around it):\n\n" + template(), file=sys.stderr)
        return 2
    errs, warns, _ = check_text(text, r)
    if errs:
        print("agent-kit: pl check blocks this plan. Fix it, then present it again:", *(f"- {e}" for e in errs), sep="\n", file=sys.stderr)
        return 2
    if warns:
        print(json.dumps({"systemMessage": "pl check: " + " | ".join(warns)}, ensure_ascii=False))
    return OK


def hook_post(text: str, r: Path) -> int:
    acc = r / ACCEPTED
    if not parse(text)["steps"]:  # a Lite plan needs no file; an older accepted plan must not outlive it
        acc.unlink(missing_ok=True)
        return OK
    if not (acc.parent / ".gitignore").exists():
        write(acc.parent / ".gitignore", "*\n")
    write(acc, text.replace("\r", "").rstrip("\n") + "\n")
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext":
          f"agent-kit saved the accepted plan to {ACCEPTED.as_posix()}. Before editing any code: create the task branch "
          "(git switch -c feat/short-name) unless you are on it, then run pl apply, then pl step 1."}}))
    return OK


def cmd_hook(a, r):
    try:
        # bytes, not sys.stdin.read(): the hook JSON is UTF-8, the default encoding of a Windows console is not
        data = as_dict(json.loads(sys.stdin.buffer.read().decode("utf-8", "replace") or "{}"))
    except ValueError:
        return OK
    if data.get("tool_name") != "ExitPlanMode":
        return OK
    cwd = data.get("cwd")
    if isinstance(cwd, str) and cwd and Path(ak.native_path(cwd)).is_dir():
        os.chdir(ak.native_path(cwd))
    r = ak.repo_root()
    if r is None:  # not a repository: no branch, no scope check, nothing to enforce
        return OK
    tool_in, tool_out = as_dict(data.get("tool_input")), as_dict(data.get("tool_response"))
    if data.get("hook_event_name") == "PostToolUse":
        text = hook_plan(tool_out, "filePath") or hook_plan(tool_in, "planFilePath")
        return hook_post(text, r) if text else OK
    text = hook_plan(tool_in, "planFilePath")
    return hook_pre(text, r) if text else OK


def main() -> int:
    ak.utf8_stdio()
    ap = argparse.ArgumentParser(prog="plan", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("template"); s.add_argument("--goal", default=""); s.add_argument("--steps", type=int, default=3)
    sp.add_parser("path")
    s = sp.add_parser("check"); s.add_argument("file", nargs="?")
    s = sp.add_parser("apply"); s.add_argument("file", nargs="?")
    s = sp.add_parser("step"); s.add_argument("n", type=int); s.add_argument("file", nargs="?")
    sp.add_parser("hook", help="Claude Code PreToolUse/PostToolUse hook for ExitPlanMode")
    a = ap.parse_args()
    return {"template": cmd_template, "path": cmd_path, "check": cmd_check, "apply": cmd_apply, "step": cmd_step,
            "hook": cmd_hook}[a.cmd](a, root())


if __name__ == "__main__":
    sys.exit(main())
