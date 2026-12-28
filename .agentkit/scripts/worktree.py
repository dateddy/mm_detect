#!/usr/bin/env python3
"""worktree - a folder and a branch of its own for one task, and the clean-up after its merge.

  worktree.py new <branch>    make <repo>-<name> next to the repository, on a new branch (or on the one that exists),
                              with the Claude Code hooks of the main checkout: git does not bring the file that holds them
       --from REF             start from REF instead of the base branch
       --path DIR             another folder
  worktree.py done <branch>   after the merge: keep the task notes, then delete the folder and the branch.
                              Refuses while something is not merged, not committed, or only there

Both can be run again. Neither merges, pushes or deletes a remote branch.
Exit: 0 OK, 1 BLOCK (nothing was removed; says what to do), 2 WARN (show the user).
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akcore as ak  # noqa: E402
import guard  # noqa: E402

OK, BLOCK, WARN = 0, 1, 2
LOCAL, TEAM = ".claude/settings.local.json", ".claude/settings.json"
KIT_SCRIPT = re.compile(r"\.agentkit/[\w./-]+\.\w+")
GIT_HOOKS = ("pre-commit", "commit-msg", "pre-push")


class Stop(Exception):
    """A BLOCK with its message."""


def git(cwd: Path, *args: str) -> tuple[int, str]:
    """(exit code, stdout and stderr) of git: what it complains about is shown to the user."""
    p = subprocess.run(["git", "-c", "core.quotepath=false", *args], cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout.strip()


def commit_of(cwd: Path, ref: str) -> str:
    rc, out = ak.git(["rev-parse", "--verify", "-q", f"{ref}^{{commit}}"], cwd)
    return out.strip() if rc == 0 else ""


def same(a: Path, b: Path) -> bool:
    return ak._norm(a) == ak._norm(b)


def inside(path: Path, folder: Path) -> bool:
    return (ak._norm(path) + "/").startswith(ak._norm(folder) + "/")


def read(path: Path) -> bytes:
    return path.read_bytes() if path.is_file() else b""


class Trees:
    """The worktrees of the repository; home is the main checkout (the current one when the repository is bare)."""

    def __init__(self) -> None:
        here = ak.repo_root()
        if here is None:
            raise Stop("not inside a git repository")
        self.all: list[dict] = []
        for block in re.split(r"\n\s*\n", ak.git(["worktree", "list", "--porcelain"], here)[1].strip()):
            tree = dict(line.partition(" ")[::2] for line in block.splitlines())
            if tree.get("worktree"):
                self.all.append({**tree, "path": Path(tree["worktree"]), "branch": re.sub("^refs/heads/", "", tree.get("branch", ""))})
        self.home = self.all[0]["path"] if self.all and "bare" not in self.all[0] else here
        self.cfg = ak.Cfg(self.home, warn=False)

    def of(self, branch: str) -> dict | None:
        tree = next((t for t in self.all if t["branch"] == branch), None)
        if tree and same(tree["path"], self.home):
            raise Stop(f"'{branch}' is the branch of the main checkout, {self.home.as_posix()}. Switch that folder to another branch first")
        if tree and not tree["path"].is_dir():
            raise Stop(f"the folder of '{branch}' is gone: {tree['path'].as_posix()}. Run: git worktree prune, then this command again")
        return tree


def branch_name(t: Trees, name: str) -> str:
    rc, out = ak.git(["check-ref-format", "--branch", name], t.home)
    if rc:
        raise Stop(f"'{name}' is not a valid branch name. Use <type>/<short-name>, for example feat/search")
    if t.cfg.is_protected(out.strip()):
        raise Stop(f"'{out.strip()}' is a protected branch. Name the task branch, for example feat/search")
    return out.strip()


def folder_name(branch: str) -> str:
    """feat/search -> search. Letters of every language stay: without them two branches could share a folder name."""
    return re.sub(r"[^\w.-]+", "-", branch.partition("/")[2] or branch).strip("-.") or "task"


# ---------------------------------------------------------------- new
def missing_for_hooks(t: Trees, ref: str) -> list[str]:
    """What the hooks of the main checkout need and ref does not have. A hook whose script is missing fails, and Claude Code then
    lets the command through: the guards would be off without a word."""
    need: list[str] = []
    for name in (LOCAL, TEAM):
        used = KIT_SCRIPT.findall(read(t.home / name).decode("utf-8", "replace").replace("\\", "/"))
        need += [name] * bool(used and name == TEAM) + used
    return [f for f in dict.fromkeys(need) if ak.git(["cat-file", "-e", f"{ref}:{f}"], t.home)[0]]


def check_kit_version(t: Trees, path: Path) -> int:
    """The settings file belongs to the kit of the main checkout. With older scripts under it the new folder has weaker guards."""
    kit = ".agentkit/scripts"
    rc, last = ak.git(["log", "-1", "--format=%H", "HEAD", "--", kit], t.home)
    if rc or not last.strip():
        return OK
    if ak.git(["diff", "--quiet", "HEAD", "--", kit], t.home)[0] == 1:
        print(f"WARN: {t.home.as_posix()} has changes in {kit} that are not committed, so the new folder has an older version of the kit. "
              "Commit them, then merge that into the branch here")
        return WARN
    if ak.git(["merge-base", "--is-ancestor", last.strip(), "HEAD"], path)[0] == 0:
        return OK
    here = ak.current_branch(t.home) or last.strip()[:9]
    print(f"WARN: this folder has an older version of the kit than {t.home.as_posix()}, so its guards let more through. "
          f"Run there: git merge {here}  (or merge {here} into the base branch and start again)")
    return WARN


def bring_settings(t: Trees, path: Path) -> int:
    """Copy the uncommitted settings file; one that is there already is kept."""
    mine, theirs = read(t.home / LOCAL), read(path / LOCAL)
    if mine and not theirs:
        (path / LOCAL).parent.mkdir(parents=True, exist_ok=True)
        (path / LOCAL).write_bytes(mine)
        if ak.git(["check-ignore", "-q", LOCAL], path)[0]:  # personal: it must not end up in a commit of the task
            exclude = ak.git_common_dir(path) / "info" / "exclude"
            exclude.parent.mkdir(exist_ok=True)
            text = read(exclude)
            exclude.write_bytes(text + b"\n" * bool(text and not text.endswith(b"\n")) + LOCAL.encode() + b"\n")
        theirs = mine
    if KIT_SCRIPT.search((theirs + read(path / TEAM)).decode("utf-8", "replace")):
        return OK
    if KIT_SCRIPT.search((mine + read(t.home / TEAM)).decode("utf-8", "replace")):
        print(f"WARN: {(path / LOCAL).as_posix()} has no guard hooks, the one in {t.home.as_posix()} does. It was kept; "
              "delete it and run this again to get them")
        return WARN
    print("note: no guard hooks in the main checkout, so none here either (install.py --guards adds them)")
    return OK


def check_git_hooks(t: Trees, path: Path) -> int:
    """Worktrees share .git/hooks, but a relative core.hooksPath points into each one, and its files may be ignored by git."""
    def folder(root: Path) -> Path:
        return root / ak.git(["rev-parse", "--git-path", "hooks"], root)[1].strip()

    lost = [h for h in GIT_HOOKS if (folder(t.home) / h).is_file() and not (folder(path) / h).is_file()]
    if lost:
        print(f"WARN: the git hooks {', '.join(lost)} do not run in the new folder: {folder(path).as_posix()} does not have them")
    return WARN if lost else OK


def cmd_new(a) -> int:
    t = Trees()
    branch = branch_name(t, a.branch)
    tree = t.of(branch)
    if tree:
        path = tree["path"]
        print(f"OK: '{branch}' has a worktree already")
    else:
        path = Path(os.path.abspath(a.path)) if a.path else t.home.parent / f"{t.home.name}-{folder_name(branch)}"
        if any(inside(path, x["path"]) for x in t.all if "bare" not in x):
            raise Stop(f"{path.as_posix()} is inside a checkout of this repository. Give a folder outside it: --path DIR")
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise Stop(f"{path.as_posix()} exists and is not empty. Give another folder: --path DIR")
        remote = f"origin/{branch}"
        if commit_of(t.home, f"refs/heads/{branch}"):
            if a.from_:
                raise Stop(f"branch '{branch}' exists, so --from has no effect. Leave it out, or choose another branch name")
            ref, args = branch, [branch]
        elif not a.from_ and commit_of(t.home, f"refs/remotes/{remote}"):
            ref, args = remote, ["--track", "-b", branch, remote]
        else:
            ref = a.from_ or t.cfg.base_ref()
            if not commit_of(t.home, ref or "HEAD"):
                raise Stop(f"--from {ref}: no such branch or commit" if ref else "the repository has no commit yet")
            ref = ref or "HEAD"
            args = ["--no-track", "-b", branch, commit_of(t.home, ref)]
        lost = missing_for_hooks(t, ref)
        if lost:
            here = ak.current_branch(t.home)
            way = f", or start from the branch that has it: --from {here}" if here and here != ref and not missing_for_hooks(t, here) else ""
            raise Stop(f"{ref} does not have {', '.join(lost[:3])}{' …' if len(lost) > 3 else ''}, so the guard hooks would do nothing there. "
                       f"Commit the kit and merge it into {ref} first{way}")
        flags = args[:-1]
        rc, out = git(t.home, "worktree", "add", *flags, "--", str(path), args[-1])
        if rc:
            raise Stop(f"git worktree add failed:\n{out}")
        print(f"OK: {branch}, starting from {ref} ({commit_of(path, 'HEAD')[:9]})")
    code = max(bring_settings(t, path), check_kit_version(t, path), check_git_hooks(t, path))
    behind = guard.worktree_losses(str(t.home))
    if behind and not tree:
        print(f"not there, because git does not have it: {', '.join(behind[:8])}{f' and {len(behind) - 8} more' if len(behind) > 8 else ''}")
    print(f'NEXT: open it as a project of its own, so that its hooks run: code -n "{path.as_posix()}"  or  cd "{path.as_posix()}", then claude\n'
          f"after the merge, from {t.home.as_posix()}: {Path(sys.executable).stem} .agentkit/scripts/worktree.py done {branch}")
    return code


# ---------------------------------------------------------------- done
def merged_into(t: Trees, branch: str) -> str:
    """The base branch or a protected one, here or on the remote, that has every commit of branch."""
    base = re.sub("^origin/", "", t.cfg.base_ref())
    if not base:
        raise Stop("no base branch found. Set notes.base_branch in .agentkit.json")
    known = ak.git_lines(["for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes/origin"], t.home)
    others = [r for r in known if t.cfg.is_protected(re.sub("^refs/(heads|remotes/origin)/", "", r))]
    for ref in (f"refs/heads/{base}", f"refs/remotes/origin/{base}", *others):
        if commit_of(t.home, ref) and ak.git(["merge-base", "--is-ancestor", f"refs/heads/{branch}", ref], t.home)[0] == 0:
            return re.sub("^refs/(heads|remotes)/", "", ref)
    raise Stop(f"'{branch}' is not merged into {base}, so nothing was removed. Merging is the user's decision: git merge --no-ff {branch}. "
               "Merged as a squash, or not wanted any more? Then the user can delete it with git worktree remove and git branch -D")


def keep_notes(t: Trees, path: Path) -> list[str]:
    """Copy the task notes git does not have to the main checkout; a different one there is kept as <name>.old."""
    tasks = ak.Cfg(path, warn=False).notes_dir() / "tasks"
    kept = []
    for f in sorted(tasks.glob("*.md")) if tasks.is_dir() else ():
        if ak.git(["ls-files", "--error-unmatch", "--", f.name], tasks)[0] == 0:
            continue
        to = t.cfg.notes_dir() / "tasks" / f.name
        if read(to) != f.read_bytes():
            to.parent.mkdir(parents=True, exist_ok=True)
            if to.exists():
                os.replace(to, f"{to}.old")
            to.write_bytes(f.read_bytes())
        kept.append(f.name)
    return kept


def in_use(path: Path) -> bool:
    """Windows cannot delete a folder that a program has open, and git would stop half way. Renaming fails in the same case, at once."""
    if not ak.IS_NT:
        return False
    aside = path.with_name(path.name + ".moving")
    try:
        os.rename(path, aside)
    except OSError:
        return True
    os.rename(aside, path)
    return False


def cmd_done(a) -> int:
    t = Trees()
    branch = branch_name(t, a.branch)
    tree = t.of(branch)
    if not commit_of(t.home, f"refs/heads/{branch}"):
        others = ", ".join(x["branch"] for x in t.all if x["branch"] and not same(x["path"], t.home))
        raise Stop(f"no branch '{branch}'. Worktrees: {others or 'none'}")
    base = merged_into(t, branch)
    if tree:
        path = tree["path"]
        if inside(Path.cwd(), path):
            raise Stop(f'you are in the folder that would be deleted. Run this from the main checkout: cd "{t.home.as_posix()}"')
        if "locked" in tree:
            raise Stop(f'the worktree is locked ({tree["locked"] or "no reason given"}). If nobody needs it: git worktree unlock "{path.as_posix()}"')
        changed = ak.git_lines(["status", "--porcelain", "--untracked-files=all"], path)
        if changed:
            raise Stop(f"{path.as_posix()} has work that is not committed: {', '.join(x[3:] for x in changed[:8])}. Commit it and merge again, or ask the user")
        only_there = guard.worktree_losses(str(path))
        if only_there:
            print(f"WARN: nothing was removed. Only in {path.as_posix()}, and git cannot bring it back:")
            print("\n".join(f"- {x}" for x in only_there[:15]))
            print("Ask the user what to keep. Move that to the main checkout, delete the rest, then run this again")
            return WARN
        if in_use(path):
            raise Stop(f"{path.as_posix()} is in use. Close the editor, terminal and Claude Code session that have it open, then run this again")
        kept = keep_notes(t, path)
        rc, out = git(t.home, "worktree", "remove", str(path))
        if rc:
            raise Stop(f"git worktree remove failed, the branch was kept. Fix it, then run this again:\n{out}")
        print(f"OK: removed {path.as_posix()}" + (f"; its task notes are in {(t.cfg.notes_dir() / 'tasks').as_posix()}: {', '.join(kept)}" if kept else ""))
    rc, out = git(t.home, "branch", "-D", branch)  # -d compares with HEAD or the upstream, not with the base it was merged into
    if rc:
        raise Stop(f"git branch failed:\n{out}")
    print(f"OK: deleted branch {branch} (merged into {base})")
    if commit_of(t.home, f"refs/remotes/origin/{branch}"):
        print(f"note: origin/{branch} is still there; deleting it is the user's decision")
    return OK


def main() -> int:
    ak.utf8_stdio()
    ap = argparse.ArgumentParser(prog="worktree", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("new")
    s.add_argument("branch")
    s.add_argument("--from", dest="from_", metavar="REF")
    s.add_argument("--path", metavar="DIR")
    sp.add_parser("done").add_argument("branch")
    a = ap.parse_args()
    try:
        return {"new": cmd_new, "done": cmd_done}[a.cmd](a)
    except (Stop, OSError) as e:
        print(f"BLOCK: {e}")
        return BLOCK


if __name__ == "__main__":
    sys.exit(main())
