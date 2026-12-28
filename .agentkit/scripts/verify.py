#!/usr/bin/env python3
"""verify - the single "is this done?" gate: format, lint, typecheck, tests, integrity, diff-cover, plan scope.

  verify.py                 full run (plain CLI): every stage, exit 0 PASS / 1 FAIL / 2 PASS WITH TEST CHANGES or
                            NOTHING VERIFIED (no lint, typecheck or test command ran)
  verify.py --push          git pre-push: same exit codes; stages from verify.push_stages (default: all)
  verify.py --hook          Claude Code Stop hook; stages from verify.hook_stages (default: lint tests integrity scope)
  verify.py --edit [FILE]   PostToolUse hook: ruff check --fix + ruff format on that one file (FILE, or JSON on stdin)
  verify.py --stages a,b    only these stages (alias --only; names: format lint typecheck tests integrity diff-cover scope)
  verify.py --affected      tests: only those in the blast radius of the changed files (skips diff-cover)
  verify.py --since REV     integrity: judge the test changes since REV instead of HEAD (wave.py: since the wave began)
  verify.py --detect        print the command each stage would run, and why
  verify.py --print-migrated-config   print the `verify` block equal to the current config (JSON, to paste; writes nothing)

Exit codes. CLI and --push: 0 pass, 1 fail, 2 pass but test files were deleted, skipped or weakened (ask the user);
plain CLI also 2 when nothing was verified. Tests run with pytest; under "auto" a repository whose pytest is missing or
broken falls back to `python -m unittest discover` when it has unittest.TestCase tests.
--hook: 0 pass, 2 fail (exit 2 stops Claude from finishing and feeds stderr back; exit 1 would not block). It blocks
only on what the agent can fix alone; a plan saved but not applied (no task note) is a SKIP. If the hook JSON on stdin
has "stop_hook_active": true (Claude is already continuing because of a Stop hook) it never exits 2: it prints the
summary and exits 0, so a stop is blocked at most once per chain. It also exits 0 at once when nothing changed against
the base branch, when nothing changed since its last PASS, and while subagents are still working on the tree. A finding
it has blocked on before is reported but does not block again (.agentkit/state/stop.json; a PASS clears it).
--edit: 0, or 2 when ruff left problems or is missing. All output goes to stderr; the VERDICT line
is the result. Full logs: .agentkit/logs/verify-<stage>.log.

Config (.agentkit.json, block `verify`): <stage>: "auto" | "<command>" | false, plus ruff_cmd, pytest_cmd, pytest_args,
diff_cover_cmd, fail_under, coverage_xml, scope_ignore, hook_stages, push_stages. The 0.5.0 keys (guards.ruff, guards.pytest,
guards.*_cmd, guards.hook_stages, verify.test, ...) still work and print a deprecation WARN. A missing tool fails a stage
that is required; under "auto" the stage is a SKIP and a passing VERDICT names it (NOT CHECKED: ...). The scope stage is
skipped when the branch has no plan (lite path).
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import importlib.util
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import akcore as ak  # noqa: E402
from guard import running_steps  # noqa: E402
from plan import base_line, load_json, planned_files, planned_tests, write_state  # noqa: E402

HERE = Path(__file__).resolve().parent
ALL_STAGES = ("format", "lint", "typecheck", "tests", "integrity", "diff-cover", "scope")
PROJECT_STAGES = ("lint", "typecheck", "tests")  # formatting alone verifies nothing
NO_AFFECTED = "no affected tests"
NOT_NARROWED = "the test command cannot be narrowed to affected tests"
HOOK_DEFAULT = ("lint", "tests", "integrity", "scope")
QUIET = {"format", "typecheck", "integrity"}  # a SKIP row of these is not printed (the 0.5.0 summary had four rows)
KEY = {"diff-cover": "diff_cover"}
ALIAS = {"test": "tests", "diff_cover": "diff-cover"}
HEAD_FIRST = {"format", "lint", "typecheck"}  # the useful part of these tools' output comes first
MAX_LINES = 15
STOP_RE = re.compile(r'"stop_hook_active"\s*:\s*true')
TEST_PATH = re.compile(r"(^|/)(tests?|__tests__|spec)/|(^|/)test_[^/]*\.py$|_test\.(py|go)$|\.(test|spec)\.[jt]sx?$")
SKIP_RE = re.compile(r"""pytest\.mark\.(skip|xfail)|pytest\.(skip|xfail|importorskip)\(|unittest\.(skip|expectedFailure)|\bSkipTest\b|\.skipTest\(|"""
                     r"""\b(it|test|describe|suite|context)\.(skip|todo|only)\(|(?<![.\w])(xit|xtest|xdescribe)\(|(?<![.\w])(fit|fdescribe)\(\s*['"`]|"""
                     r"""\bt\.Skip(f|Now)?\(|\#\[ignore|@Disabled\b|@Ignore\b|\bcollect_ignore""")
DESELECT_RE = re.compile(r"--(ignore(-glob)?|deselect)\b|addopts.*\s-[km]\b")  # in a file of TEST_CONFIG
TEST_CONFIG = ("pyproject.toml", "setup.cfg", "tox.ini", "pytest.ini", ".pytest.ini", "conftest.py", "package.json")
TEST_DEF = re.compile(r"""^\s*(?:async\s+)?def\s+(test\w*)|^\s*func\s+(Test\w+)|(?<![.\w])(?:it|test)\(\s*['"`]([^'"`]+)""")
CODE_FILES = [f"*.{x}" for x in "py pyi js jsx mjs cjs ts tsx mts cts vue svelte go rs java kt kts scala cs rb php swift c cc cpp h hpp toml cfg ini".split()]
CODE_FILES += ["*package.json"]
NOT_OURS = [":(exclude).agentkit", ":(exclude).claude"]  # an upgrade of the kit is no change of the tests
MAX_COMMITTED = 6  # lines about test changes in earlier commits of the branch


RUFF_EXCLUDE = ["--extend-exclude", ".agentkit", "--extend-exclude", ".claude"]
# the switch key to tell the user about, per stage, for the 0.5.0 layout
GUARDS_SWITCH = {"lint": "guards.ruff", "format": "guards.ruff", "tests": "guards.pytest", "diff-cover": "guards.diff_cover",
                 "scope": "guards.scope"}


def switch_name(cfg: ak.Cfg, stage: str) -> str:
    """guards.* while the user still has the 0.5.0 layout, else verify.<stage>."""
    if cfg.uses_guards() and not cfg.has_new_keys():
        return GUARDS_SWITCH.get(stage, f"verify.{stage}")
    return f"verify.{stage.replace('-', '_')}"


def default_ignores(cfg: ak.Cfg, xml: str) -> list[str]:
    custom = ak.as_list(cfg.verify("scope_ignore"))
    pats = custom or [".agentkit/*", ".agentkit.json", f"{cfg.get('notes.dir', 'notes')}/*", "FAILURES.md", ".coverage",
                      ".coverage.*", "coverage.xml"]
    skills = cfg.root / ".agentkit" / "skills"  # what the installer writes into .claude/ is no more part of a task than .agentkit/
    ours = [f".claude/skills/{d.name}/*" for d in skills.iterdir()] if skills.is_dir() else []
    return [*pats, xml, ".agentkit/logs/*", ".agentkit/state/*", ".agentkit/cache/*", ".agentkit/tmp/*", ".claude/agents/ak-*.md", *ours,
            "__pycache__/*", "*/__pycache__/*", ".pytest_cache/*", ".ruff_cache/*"]


def ignored(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(path, p) for p in patterns if p)


def changed_files(root: Path, base: str, patterns: list[str]) -> list[str]:
    """Paths changed on the branch (base...HEAD), uncommitted and untracked, minus ignored ones, in order, unique."""
    out: list[str] = []
    if base:
        out += ak.git_lines(["diff", "--name-only", f"{base}...HEAD"], root)
    out += ak.git_lines(["diff", "--name-only", "HEAD"], root)
    out += ak.git_lines(["ls-files", "--others", "--exclude-standard"], root)
    seen: set[str] = set()
    res = []
    for f in out:
        if f in seen:
            continue
        seen.add(f)
        if not ignored(f, patterns):
            res.append(f)
    return res


class Abort(Exception):
    def __init__(self, rc: int) -> None:
        super().__init__(rc)
        self.rc = rc


def say(*lines: str) -> None:
    for line in lines:
        print(line, file=sys.stderr)


class Res:
    """Outcome of one stage: PASS, FAIL, WARN (test changes), SKIP. unchecked: a SKIP of a stage that should have run but
    could not (missing tool, no report), not one skipped by design or by the user's choice; the VERDICT line names it."""

    def __init__(self, status: str, note: str = "", detail: str = "", unchecked: bool = False) -> None:
        self.status, self.note, self.detail, self.unchecked = status, note, detail, unchecked


def not_checked(note: str) -> Res:
    return Res("SKIP", note, unchecked=True)


class Ctx:
    def __init__(self, root: Path, cfg: ak.Cfg, mode: str, args: argparse.Namespace) -> None:
        self.root, self.cfg, self.mode, self.args = root, cfg, mode, args
        self.branch = ak.current_branch(root)
        self.base = cfg.base_ref()
        self.head = ak.git(["rev-parse", "HEAD"], root)[1].strip()
        self.xml = str(cfg.verify("coverage_xml", ".agentkit/coverage.xml"))
        self.ignores = default_ignores(cfg, self.xml)
        self.changed: list[str] = []
        self.tests_rc = 0
        self.selected: list[str] = []
        self.narrow = mode == "hook" or args.affected
        self._detected: dict | None = None
        self.failed = False

    @property
    def detected(self) -> dict:
        if self._detected is None:
            self._detected = detect(self.root)
        return self._detected

    def tool(self, key: str, default: str) -> list[str]:
        return str(self.cfg.verify(key, default)).split() or [default]

    def py_targets(self) -> list[str] | None:
        """Paths handed to ruff: '.' for a full run, the changed python files for the Stop hook (None = nothing to check)."""
        if self.mode != "hook":
            return ["."]
        files = [f for f in self.changed if f.endswith(".py") and (self.root / f).is_file()]
        return files or None


# ---------------------------------------------------------------- stage plumbing
def read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def disabled(ctx: Ctx, stage: str) -> str | None:
    if stage in ("format", "lint", "typecheck", "tests") and ctx.cfg.is_null(stage):
        return f"disabled: {switch_name(ctx.cfg, stage)}=null"
    raw = ctx.cfg.verify(KEY.get(stage, stage), "auto")
    if raw is False or raw == "" or (not isinstance(raw, (dict, list)) and ak.is_off(raw)):
        return f"disabled: {switch_name(ctx.cfg, stage)}={'false' if raw != '' else repr('')}"
    return None


def custom_cmd(ctx: Ctx, stage: str) -> str | None:
    """A command line the user wrote for format / lint / typecheck / tests (verify.<stage>: "<command>")."""
    if stage not in ("format", "lint", "typecheck", "tests"):
        return None
    raw = ctx.cfg.verify(stage, "auto")
    return raw.strip() if isinstance(raw, str) and raw.strip() and raw.strip().lower() != "auto" else None


def required(cfg: ak.Cfg, stage: str, tool_key: str = "") -> bool:
    """A missing tool FAILs the stage (instead of SKIP) when the user asked for it: verify.<stage> is true, or the tool
    command key (ruff_cmd, pytest_cmd, diff_cover_cmd) is set. The default, "auto", skips what is not installed."""
    return cfg.verify(KEY.get(stage, stage), "auto") is True or bool(tool_key and cfg.explicit(tool_key))


def missing_tool(ctx: Ctx, tool: str, stage: str, tool_key: str = "") -> Res | None:
    if ak.resolve_exe(tool) or ak.has_tool(tool):
        return None
    if required(ctx.cfg, stage, tool_key):
        return Res("FAIL", detail=f"{tool} not found: install it, or set {switch_name(ctx.cfg, stage)} to false in "
                                  ".agentkit.json to skip this stage")
    return not_checked(f"{tool} not found (auto; set {switch_name(ctx.cfg, stage)} to true to require it)")


def run_detected(ctx: Ctx, stage: str, cmd: str) -> Res:
    """A command found by detect(): the project configures that tool, but it may not be installed here."""
    if not required(ctx.cfg, stage) and not ak.has_tool(cmd.split()[0]):
        return not_checked(f"{cmd.split()[0]} not found (auto; set {switch_name(ctx.cfg, stage)} to true to require it)")
    return run_shell_stage(ctx, stage, cmd)


def write_log(ctx: Ctx, stage: str, text: str) -> None:
    d = ctx.root / ".agentkit" / "logs"
    try:
        d.mkdir(parents=True, exist_ok=True)
        gi = d / ".gitignore"
        if not gi.exists():
            gi.write_text("*\n", encoding="utf-8")
        (d / f"verify-{stage}.log").write_text(text, encoding="utf-8")
    except OSError:
        pass


def finish(ctx: Ctx, stage: str, rc: int, out: str) -> Res:
    write_log(ctx, stage, out)
    return Res("PASS" if rc == 0 else "FAIL", detail=out)


def run_argv_stage(ctx: Ctx, stage: str, argv: list[str]) -> Res:
    rc, out = ak.run_argv(argv, ctx.root)
    return finish(ctx, stage, rc, out)


def run_shell_stage(ctx: Ctx, stage: str, cmd: str) -> Res:
    rc, out = ak.run_shell(cmd, ctx.root)
    return finish(ctx, stage, rc, out)


# ---------------------------------------------------------------- detection (tools other than ruff and pytest)
def detect(root: Path) -> dict[str, tuple[str, str]]:
    """stage -> (shell command, why) for projects that do not use ruff / pytest. A stage not listed runs ruff / pytest."""
    found: dict[str, tuple[str, str]] = {}
    pyproject, setup_cfg = read(root / "pyproject.toml"), read(root / "setup.cfg")
    reqs = (" ".join(read(p) for p in root.glob("requirements*.txt")) + pyproject).lower()
    python_proj = bool(pyproject or setup_cfg or list(root.glob("requirements*.txt")) or (root / "setup.py").exists()
                       or (root / "ruff.toml").exists() or (root / ".ruff.toml").exists())
    ruff_cfg = "[tool.ruff" in pyproject or (root / "ruff.toml").exists() or (root / ".ruff.toml").exists() or "ruff" in reqs
    if python_proj:
        if not ruff_cfg and ((root / ".flake8").exists() or "[flake8]" in setup_cfg):
            found["lint"] = ("flake8", "flake8 configured")
        if not ruff_cfg and "[tool.black" in pyproject:
            found["format"] = ("black --check .", "black configured")
        if "[tool.mypy" in pyproject or (root / "mypy.ini").exists() or "[mypy" in setup_cfg:
            found["typecheck"] = ("mypy .", "mypy configured")
        elif (root / "pyrightconfig.json").exists() or "[tool.pyright" in pyproject:
            found["typecheck"] = ("pyright", "pyright configured")
    pkg = root / "package.json"
    if pkg.exists():
        try:
            scripts = json.loads(read(pkg)).get("scripts", {})
        except (ValueError, AttributeError):
            scripts = {}
        pm = "pnpm" if (root / "pnpm-lock.yaml").exists() else "yarn" if (root / "yarn.lock").exists() \
            else "bun" if (root / "bun.lockb").exists() else "npm"
        for stage, names in (("format", ["format:check", "fmt:check"]), ("lint", ["lint"]),
                             ("typecheck", ["typecheck", "type-check", "tsc"]), ("tests", ["test"])):
            name = next((n for n in names if n in scripts), None)
            if name and "no test specified" not in scripts[name] and stage not in found and (stage == "typecheck" or not python_proj):
                found[stage] = (f"{pm} run {name}", f"package.json script '{name}'")
        if "typecheck" not in found and (root / "tsconfig.json").exists():
            found["typecheck"] = ("npx tsc --noEmit", "tsconfig.json present")
    if not python_proj:
        if (root / "go.mod").exists():
            found.setdefault("lint", ("go vet ./...", "go.mod"))
            found.setdefault("tests", ("go test ./...", "go.mod"))
        if (root / "Cargo.toml").exists():
            found.setdefault("lint", ("cargo clippy -q -- -D warnings", "Cargo.toml"))
            found.setdefault("tests", ("cargo test -q", "Cargo.toml"))
    mk = read(root / "Makefile")
    for stage, target in (("typecheck", "typecheck"), ("lint", "lint"), ("tests", "test"), ("format", "format")):
        if stage not in found and re.search(rf"^{target}:", mk, re.M) and (stage == "typecheck" or not python_proj):
            found[stage] = (f"make {target}", "Makefile target")
    return found


# ---------------------------------------------------------------- affected tests
def affected_tests(ctx: Ctx) -> tuple[list[str] | None, str]:
    """Test files in the blast radius of the changed files, or (None, why) when unknown."""
    rm = HERE / "repomap.py"
    if not rm.is_file():
        return None, "repomap.py not installed"
    try:
        rc, out = ak.run_argv([sys.executable, str(rm), "--zone-from-diff", "--json"], ctx.root)
    except OSError as e:
        return None, str(e)
    if rc != 0:
        first = next(iter(out.strip().splitlines()), "no output")
        return None, f"repomap exited {rc}: {first}"[:200]
    try:
        return list(json.loads(out)["tests"]), ""
    except (ValueError, KeyError):
        return None, "repomap returned invalid JSON"


def narrow_test_cmd(root: Path, cmd: str, tests: list[str]) -> str | None:
    """The test command restricted to `tests`, or None if that runner is not supported."""
    if "-m pytest" in cmd or cmd.split()[:1] == ["pytest"]:
        return cmd + " " + " ".join(f'"{x}"' for x in tests)
    if "-m unittest" in cmd:
        py = cmd.split(" -m unittest")[0]
        files = [x for x in tests if x.endswith(".py")]
        if all((root / Path(x).parent / "__init__.py").exists() for x in files):
            return f"{py} -m unittest " + " ".join(x[:-3].replace("/", ".") for x in files)
        dirs = ", ".join(repr(d) for d in dict.fromkeys(Path(x).parent.as_posix() for x in files))
        argv = ", ".join(repr(s) for s in ["unittest", *(Path(x).stem for x in files)])
        return f'{py} -c "import sys, unittest; sys.path[:0] = [{dirs}]; unittest.main(module=None, argv=[{argv}])"'
    return None


# ---------------------------------------------------------------- stages
def ruff_argv(ctx: Ctx, stage: str, targets: list[str]) -> list[str]:
    force = ["--force-exclude"] if targets != ["."] else []
    if stage == "lint":
        return [*ctx.tool("ruff_cmd", "ruff"), "check", "--quiet", "--output-format", "concise", *force, *RUFF_EXCLUDE, *targets]
    return [*ctx.tool("ruff_cmd", "ruff"), "format", "--check", *force, *RUFF_EXCLUDE, *targets]


def format_with_lint(ctx: Ctx) -> bool:
    """On the ruff path `lint` also runs `ruff format --check`, as in 0.5.0; a user or detected formatter runs as `format`."""
    return disabled(ctx, "format") is None and not custom_cmd(ctx, "format") and "format" not in ctx.detected


def has_python(root: Path) -> bool:
    """A file for ruff to read: tracked or untracked, not ignored, and not one of the kit's own scripts (RUFF_EXCLUDE)."""
    skip = [f":(exclude){d}" for d in RUFF_EXCLUDE[1::2]]
    return bool(ak.git_lines(["ls-files", "--cached", "--others", "--exclude-standard", "--", "*.py", "*.pyi", "*.ipynb", *skip], root))


def stage_ruff(ctx: Ctx, stage: str) -> Res:
    """lint = ruff check (+ ruff format --check); format = a formatter other than ruff, or ruff format --check alone."""
    cmd = custom_cmd(ctx, stage)
    if cmd:
        return run_shell_stage(ctx, stage, cmd)
    if ctx.detected.get(stage):
        return run_detected(ctx, stage, ctx.detected[stage][0])
    if stage == "format" and "lint" in ctx.selected and disabled(ctx, "lint") is None and not custom_cmd(ctx, "lint"):
        return Res("SKIP", "checked with lint")
    targets = ctx.py_targets()
    if targets is None:
        return Res("SKIP", "no changed python files")
    argv = ruff_argv(ctx, stage, targets)
    miss = missing_tool(ctx, argv[0].split()[0], stage, "ruff_cmd")
    if miss:
        return miss
    if targets == ["."] and not has_python(ctx.root):
        return Res("SKIP", "no python files")  # ruff exits 0 on nothing, which is not a PASS
    rc, out = ak.run_argv(argv, ctx.root)
    if stage == "lint" and format_with_lint(ctx):
        rc2, out2 = ak.run_argv(ruff_argv(ctx, "format", targets), ctx.root)
        rc, out = rc or rc2, out + out2
    return finish(ctx, stage, rc, out)


def stage_typecheck(ctx: Ctx) -> Res:
    cmd = custom_cmd(ctx, "typecheck")
    if cmd:
        return run_shell_stage(ctx, "typecheck", cmd)
    if ctx.detected.get("typecheck"):
        return run_detected(ctx, "typecheck", ctx.detected["typecheck"][0])
    return Res("SKIP", "none configured")


def unittest_cmd(root: Path) -> str | None:
    """`python -m unittest discover ...` when the repository has unittest.TestCase tests, else None."""
    dirs = [d for d in ("tests", "test") if (root / d).is_dir()]
    files = [p for d in dirs for p in sorted((root / d).rglob("test*.py"))] + sorted(root.glob("test_*.py"))
    if not any("unittest.TestCase" in read(p) for p in files):
        return None
    d = next((d for d in dirs if any((root / d).rglob("test*.py"))), ".")
    top = " -t ." if d != "." and (root / d / "__init__.py").exists() else ""
    return f'"{Path(sys.executable).as_posix()}" -m unittest discover -s {d}{top}'


def run_unittest(ctx: Ctx, cmd: str, tests: list[str], why: str) -> Res:
    ctx.args.notes.append(f"--- note: tests: {why} - ran unittest")
    if ctx.narrow:
        cmd = narrow_test_cmd(ctx.root, cmd, tests) or cmd
    return run_shell_stage(ctx, "tests", cmd)


def cov_args(ctx: Ctx) -> list[str]:
    """The coverage options of a full pytest run. A --cov=<path> in verify.pytest_args stands alone: a second, bare --cov
    would make pytest-cov forget it."""
    extra = str(ctx.cfg.verify("pytest_args", "") or "").split()
    bare = [] if any(x == "--cov" or x.startswith("--cov=") for x in extra) else ["--cov"]
    return [*bare, f"--cov-report=xml:{ctx.xml}", *extra]


def run_python_tests(ctx: Ctx, tests: list[str]) -> Res:
    """pytest (with coverage on a full run), or unittest when pytest is missing or broken and nobody asked for pytest."""
    pytest = ctx.tool("pytest_cmd", "pytest")
    auto = not required(ctx.cfg, "tests", "pytest_cmd")
    fallback = unittest_cmd(ctx.root) if auto else None
    if auto and not ak.resolve_exe(pytest[0]) and ak.has_tool("python -m pytest"):
        pytest = [sys.executable, "-m", "pytest"]  # installed for this interpreter, but its script is not on PATH
    miss = missing_tool(ctx, pytest[0], "tests", "pytest_cmd")
    if miss:
        if fallback:
            return run_unittest(ctx, fallback, tests, "pytest not found")
        ctx.tests_rc = 1 if miss.status == "FAIL" else 0
        return miss
    extra = str(ctx.cfg.verify("pytest_args", "") or "").split()
    if ctx.narrow:
        argv = [*pytest, *extra, *tests]
    else:
        xml = ctx.root / ctx.xml
        xml.parent.mkdir(parents=True, exist_ok=True)
        if xml.exists():
            xml.unlink()
        argv = [*pytest, *cov_args(ctx)]
    rc, out = ak.run_argv(argv, ctx.root)
    if "unrecognized arguments: --cov" in out:
        if required(ctx.cfg, "diff-cover", "diff_cover_cmd") or not auto:
            out += "\npytest-cov is not installed: pip install pytest-cov, or set verify.tests to false"
        else:
            ctx.args.notes.append("--- note: tests: pytest-cov is not installed - ran without coverage, so diff-cover has no report")
            rc, out = ak.run_argv([*pytest, *extra], ctx.root)
    if rc != 0 and fallback and out.lstrip().startswith("Traceback (most recent call last)"):  # pytest died before its first line
        return run_unittest(ctx, fallback, tests, "pytest not runnable: " + out.strip().splitlines()[-1][:140])
    if rc == 5 and auto:  # pytest: no tests collected
        write_log(ctx, "tests", out)
        return not_checked("pytest collected no tests: the change is unverified by tests")
    return finish(ctx, "tests", rc, out)


def stage_tests(ctx: Ctx) -> Res:
    cmd = custom_cmd(ctx, "tests")
    detected = (ctx.detected.get("tests") or ("",))[0] if not cmd else ""
    if detected and not required(ctx.cfg, "tests") and not ak.has_tool(detected.split()[0]):
        return not_checked(f"{detected.split()[0]} not found (auto; set {switch_name(ctx.cfg, 'tests')} to true to require it)")
    cmd = cmd or detected
    tests: list[str] = []
    if ctx.narrow:
        found, why = affected_tests(ctx)
        if found is None:
            if ctx.mode == "hook":
                return not_checked(f"affected tests unavailable: {why}")
            ctx.args.notes.append(f"--- note: affected: {why} - ran the full test stage")
            ctx.narrow = False
        elif not found:
            return Res("SKIP", NO_AFFECTED)
        else:
            tests = found
    if cmd:
        if ctx.narrow:
            cmd = narrow_test_cmd(ctx.root, cmd, tests)
            if cmd is None:
                return not_checked(NOT_NARROWED)
        res = run_shell_stage(ctx, "tests", cmd)
    else:
        res = run_python_tests(ctx, tests)
        if res.status == "SKIP":
            return res
    if not ctx.narrow:
        ctx.tests_rc = 0 if res.status == "PASS" else 1
    return res


def test_changes(root: Path, rev: str) -> list[str]:
    """What the work tree does to the tests compared with rev: test files deleted or moved away, tests and assertions removed,
    skip/xfail markers added. The options pin the format of the diff: a user's diff.noprefix, an external diff tool or a
    `-diff` attribute would otherwise hide a change."""
    notes: list[str] = []
    for line in ak.git_lines(["diff", "--name-status", "-M", rev, "--", ".", *NOT_OURS], root):
        code, *names = line.split("\t")
        if not names or not TEST_PATH.search(names[0]):
            continue
        if code.startswith("D"):
            notes.append(f"test file DELETED: {names[0]}")
        elif code.startswith("R") and not TEST_PATH.search(names[-1]):
            notes.append(f"test file MOVED out of the tests: {names[0]} -> {names[-1]}")
    cur, gone = "", False
    removed: dict[str, str] = {}
    added: set[str] = set()
    for line in ak.git_lines(["diff", "-U0", "-M", "--text", "--no-color", "--no-ext-diff", "--no-textconv", "--src-prefix=a/", "--dst-prefix=b/",
                              rev, "--", *CODE_FILES, *NOT_OURS], root):
        head = re.match(r'\+\+\+ (?:"?b/(.*?)"?\t?$|/dev/null)', line)
        if head:
            cur, gone = head[1] or "", not head[1]
        elif gone or line.startswith("---"):
            continue
        elif line.startswith("+"):
            if skips(cur, line[1:]):
                notes.append(f"skip/xfail ADDED in {cur}: {line[1:].strip()[:90]}")
            added.update(m[m.lastindex] for m in TEST_DEF.finditer(line[1:]))
        elif line.startswith("-") and TEST_PATH.search(cur):
            if re.search(r"\bassert\b|expect\(|assert[A-Z]\w*\(|assert_\w+|\braises\(", line):
                notes.append(f"assertion REMOVED in {cur}: {line[1:].strip()[:90]}")
            removed.update({m[m.lastindex]: cur for m in TEST_DEF.finditer(line[1:])})
    lost = [name for name in removed if name not in added]
    if len(lost) > len(added - set(removed)):  # as many new names as lost ones: renamed
        notes += [f"test REMOVED in {removed[name]}: {name[:80]}" for name in lost]
    for f in ak.git_lines(["ls-files", "--others", "--exclude-standard", "--", ".", *NOT_OURS], root):
        if TEST_PATH.search(f):
            notes += [f"skip/xfail ADDED in {f} (new): {x.strip()[:90]}" for x in read(root / f).splitlines() if skips(f, x)]
    return list(dict.fromkeys(notes))


def skips(file: str, line: str) -> bool:
    return bool(SKIP_RE.search(line) or (Path(file).name in TEST_CONFIG and DESELECT_RE.search(line)))


def stage_integrity(ctx: Ctx) -> Res:
    """WARN for changes to tests since HEAD (or --since): nobody has seen them yet. Those in earlier commits of the branch are
    listed but do not fail the run again: the user was asked when they were new, or finds them here before the merge."""
    if ctx.args.no_guard:
        return Res("SKIP", "--no-guard")
    since = ctx.args.since or "HEAD"
    if ctx.args.since and ak.git(["rev-parse", "--verify", "-q", f"{since}^{{commit}}"], ctx.root)[0] != 0:
        return Res("FAIL", detail=f"--since: '{since}' is not a commit")
    notes = test_changes(ctx.root, since)
    start = ak.git(["merge-base", ctx.base, "HEAD"], ctx.root)[1].strip() if ctx.base else ""
    before = [n for n in test_changes(ctx.root, start) if n not in notes] if start and start != ctx.head else []
    lines = [f"  {n}" for n in notes]
    if before:
        lines += [f"  already committed on this branch ({len(before)}):", *(f"    {n}" for n in before[:MAX_COMMITTED])]
        lines += [f"    (+{len(before) - MAX_COMMITTED} more)"] if len(before) > MAX_COMMITTED else []
    note = f"{len(notes)} finding(s)" if notes else f"{len(before)} test change(s) in earlier commits" if before else ""
    return Res("WARN" if notes else "PASS", note, "\n".join(lines))


# ---------------------------------------------------------------- changed files the coverage report does not know
def coverage_rules(ctx: Ctx) -> tuple[bool, list[str]]:
    """(the project chose what is measured, its omit globs): coverage.py's config, or a --cov=<path> in the test command."""
    chosen = bool(re.search(r"--cov(=| +(?!-))\S", " ".join([str(ctx.cfg.verify("pytest_args", "") or ""), custom_cmd(ctx, "tests") or ""])))
    ini = ("coverage:run", "coverage:report")
    for name, heads in ((".coveragerc", ("run", "report")), ("setup.cfg", ini), ("tox.ini", ini),
                        ("pyproject.toml", ("tool.coverage.run", "tool.coverage.report"))):
        text = read(ctx.root / name).replace("\r", "")
        body = "\n".join(m for h in heads for m in re.findall(rf"^\[{re.escape(h)}\][^\n]*\n(.*?)(?=^\[|\Z)", text, re.M | re.S))
        if not body:
            continue

        def values(key: str) -> list[str]:
            if name.endswith(".toml"):
                m = re.search(rf"^{key}\s*=\s*(\[.*?\]|[^\n]*)", body, re.M | re.S)
                return re.findall(r"""["']([^"'\n]+)["']""", m[1]) if m else []
            found = re.findall(rf"^{key}[ \t]*[=:][ \t]*(.*(?:\n[ \t]+.*)*)", body, re.M)
            return [v.strip() for f in found for v in re.split(r"[,\n]", f) if v.strip() and not v.strip().startswith("#")]

        return chosen or any(values(k) for k in ("source", "source_pkgs", "source_dirs", "include")), values("omit")
    return chosen, []


def statement_lines(text: str) -> list[int]:
    """First lines of the statements coverage.py would count; [] when the file does not parse. Docstrings and what a
    `# pragma: no cover` line opens are left out."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    src = text.splitlines()
    found: set[int] = set()
    excluded: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        if re.search(r"#\s*pragma:\s*no\s*cover", src[node.lineno - 1]):
            excluded.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            found.add(node.lineno)
    return sorted(found - excluded)


def reported_files(xml: Path, root: Path) -> set[str] | None:
    """Repo-relative paths (lower case on Windows) in a Cobertura report, or None when it cannot be read or names no file."""
    try:
        tree = ET.parse(xml)
    except (OSError, ET.ParseError):
        return None
    sources = [s.text.strip() for s in tree.iterfind("sources/source") if s.text and s.text.strip()]
    out = set()
    for c in tree.iter("class"):
        name = c.get("filename") or ""
        for base in ("", *sources):
            try:
                path = os.path.relpath(os.path.join(root, base, name), root).replace("\\", "/")
            except ValueError:  # another drive
                continue
            out.add(path.lower() if ak.IS_NT else path)
    return out or None


def unreported_files(ctx: Ctx, untracked: list[str]) -> dict[str, list[int]]:
    """Changed Python files that no test imports, with their statement lines. `pytest --cov` leaves such a file out of the
    report, and diff-cover passes over a file it has no data for: a module without any test would count as covered."""
    chosen, omit = coverage_rules(ctx)
    known = None if chosen else reported_files(ctx.root / ctx.xml, ctx.root)
    if known is None:
        return {}
    root = ctx.root.as_posix()
    out = {}
    for f in ctx.changed:
        p = ctx.root / f
        if not f.endswith(".py") or (f.lower() if ak.IS_NT else f) in known or not p.is_file() or TEST_PATH.search(f) \
                or p.name == "conftest.py" or f.startswith((".agentkit/", ".claude/")) or (ctx.mode == "push" and f in untracked):
            continue
        if any(fnmatch.fnmatchcase(x, g) for g0 in omit for g in (g0, g0.rstrip("/") + "/*") for x in (f, f"{root}/{f}")):
            continue
        lines = statement_lines(read(p))
        if lines:
            out[f] = lines
    return out


def write_unreported(ctx: Ctx, files: dict[str, list[int]]) -> str:
    """A second Cobertura report in which every statement of `files` is uncovered; its repo-relative path."""
    top = ET.Element("coverage")
    classes = ET.SubElement(ET.SubElement(ET.SubElement(top, "packages"), "package", name="not-imported"), "classes")
    for f, nums in files.items():
        lines = ET.SubElement(ET.SubElement(classes, "class", filename=f, name=f), "lines")
        for n in nums:
            ET.SubElement(lines, "line", number=str(n), hits="0")
    rel = ".agentkit/logs/coverage-not-imported.xml"
    write_log(ctx, "diff-cover", "")  # makes the directory and its .gitignore
    ET.ElementTree(top).write(ctx.root / rel, encoding="utf-8", xml_declaration=True)
    return rel


def stage_diffcover(ctx: Ctx) -> Res:
    if ctx.args.affected:
        return Res("SKIP", "affected run has no coverage report")
    if disabled(ctx, "tests") is None and ctx.tests_rc != 0:
        return Res("SKIP", "needs passing tests")
    dc = ctx.tool("diff_cover_cmd", "diff-cover")
    under = str(ctx.cfg.verify("fail_under", 90))
    miss = missing_tool(ctx, dc[0], "diff-cover", "diff_cover_cmd")
    if miss:
        return miss
    if not ctx.base:
        return Res("FAIL", detail="no base branch found: set notes.base_branch in .agentkit.json")
    if not (ctx.root / ctx.xml).is_file() and not required(ctx.cfg, "diff-cover", "diff_cover_cmd"):
        return not_checked(f"no coverage report ({ctx.xml}): the tests stage did not write one")
    if not (ctx.root / ctx.xml).is_file():
        return Res("FAIL", detail=f"{ctx.xml} is missing: diff-cover needs the coverage report of the tests stage "
                                  f"({switch_name(ctx.cfg, 'tests')})")
    untracked = ak.git_lines(["ls-files", "--others", "--exclude-standard", "--", "*.py"], ctx.root)
    missing = unreported_files(ctx, untracked)
    argv = [*dc, ctx.xml, *([write_unreported(ctx, missing)] if missing else []), f"--compare-branch={ctx.base}", f"--fail-under={under}"]
    flag = ["--include-untracked"] if untracked and ctx.mode != "push" else []  # vf runs before the commit; a push has only commits
    rc, out = ak.run_argv([*argv, *flag], ctx.root)
    if flag and rc != 0 and "unrecognized arguments: --include-untracked" in out:
        ctx.args.notes.append("--- note: diff-cover: this version cannot see untracked files; commit, then run vf again")
        rc, out = ak.run_argv(argv, ctx.root)
    if missing:
        out = out.rstrip("\n") + f"\nNo test imports: {', '.join(missing)}. Every changed line there counts as uncovered.\n"
    res = finish(ctx, "diff-cover", rc, out)
    if missing and res.status == "PASS":  # tested lines elsewhere in the branch keep the total above fail_under: say it anyway
        names = list(missing)
        res.note = f"no test imports {', '.join(names[:5])}{f' (+{len(names) - 5} more)' if len(names) > 5 else ''}"
    return res


def branch_decisions(ctx: Ctx) -> str:
    f = ctx.cfg.notes_dir() / "decisions.md"
    if not f.is_file() or not ctx.branch:
        return ""
    keep, cur = [], False
    for line in read(f).replace("\r", "").split("\n"):
        if line.startswith("## D-"):
            parts = line.split(" · ")
            cur = len(parts) >= 4 and parts[3].strip() == ctx.branch
            continue
        if cur:
            keep.append(line)
    return "\n".join(keep)


def mentions(text: str, path: str) -> bool:
    rx = re.compile(r"(^|[^A-Za-z0-9_./-])" + re.escape(path) + r"([^A-Za-z0-9_./-]|$)")
    return any(rx.search(line) for line in text.split("\n"))


def in_plan(path: str, allowed: list[str]) -> bool:
    """path is a file of the plan, or lies in a directory of it. On Windows the case of the letters does not matter."""
    path = path.lower() if ak.IS_NT else path
    for p in allowed:
        p = p.lower() if ak.IS_NT else p
        if path == p or path.startswith(p.rstrip("/") + "/") or fnmatch.fnmatchcase(path, p):
            return True
    return False


def scope_base(ctx: Ctx, plan: Path) -> str:
    """What the scope check compares with: the plan's `Base:` branch while it is not merged, else the base branch."""
    name = base_line(plan)
    for ref in (name, f"origin/{name}") if name else ():
        if ak.git(["rev-parse", "--verify", "-q", f"{ref}^{{commit}}"], ctx.root)[0] == 0:
            merged = ak.git(["merge-base", "--is-ancestor", ref, ctx.base], ctx.root)[0] == 0
            return ctx.base if merged else ref
    return ctx.base


def stacked_on(root: Path, branch: str, base: str, bad: list[str]) -> str:
    """The unmerged local branch this one was created from, when it accounts for some of the out-of-plan files; else ""."""
    refs = ak.git_lines(["for-each-ref", "--sort=-committerdate", "--format=%(refname:short)", "--merged=HEAD",
                         f"--no-merged={base}", "refs/heads"], root)
    for ref in refs:
        if ref != branch and set(bad) & set(ak.git_lines(["diff", "--name-only", f"{base}...{ref}"], root)):
            return ref
    return ""


def unwritten_tests(ctx: Ctx, names: dict[str, int]) -> dict[str, int]:
    """The planned tests whose name is in no file of the repository (notes and the kit's own files aside)."""
    if not names:
        return {}
    skip = [f":(exclude){d}" for d in (str(ctx.cfg.get("notes.dir", "notes")).strip("/") or "notes", ".agentkit", ".claude")]
    found = set()
    args = [x for n in names for x in ("-e", n)]
    for line in ak.git_lines(["grep", "--untracked", "-I", "-h", "-o", "-w", "-F", *args, "--", ".", *skip], ctx.root):
        found.add(line.strip())
    return {n: s for n, s in names.items() if n not in found}


def stage_scope(ctx: Ctx) -> Res:
    tasks = ctx.cfg.notes_dir() / "tasks"
    plan = tasks / f"{ak.slug(ctx.branch or 'detached')}.plan.md"
    if not ctx.branch or not plan.is_file():
        return Res("SKIP", "no plan for this branch (lite path)")
    if ctx.mode == "hook" and not (tasks / f"{ak.slug(ctx.branch)}.md").is_file():
        return Res("SKIP", "plan not applied yet (no task note): run pl apply once the plan is accepted")
    if not ctx.base:
        return Res("FAIL", detail="no base branch found: set notes.base_branch in .agentkit.json")
    # the Stop hook only asks "is this file in the plan at all"; which step is due is a question for vf
    allowed, why = planned_files(plan, tasks / f"{ak.slug(ctx.branch)}.md", running_steps(ctx.root.as_posix()), every=ctx.mode == "hook")
    if why:
        return Res("FAIL", detail=why)
    logged = branch_decisions(ctx)
    base = scope_base(ctx, plan)
    changed = ctx.changed if base == ctx.base else changed_files(ctx.root, base, ctx.ignores)
    bad = [f for f in changed if not in_plan(f, allowed) and not (logged and mentions(logged, f))]
    missing = {} if ctx.mode == "hook" else unwritten_tests(ctx, planned_tests(plan, tasks / f"{ak.slug(ctx.branch)}.md", running_steps(ctx.root.as_posix())))
    if missing and not bad:
        return Res("FAIL", detail="\n".join([*(f"Planned test not written: {t} (step {n})." for t, n in list(missing.items())[:10]),
                                              "Write it, or change `Tests:` of that step in the plan and tell the user."]))
    if not bad:
        return Res("PASS", "" if base == ctx.base else f"compared with {base} (Base: in the plan)")
    lines = [f"Out-of-plan file: {f}. Log the reason in the decision log or revert." for f in bad[:10]]
    if len(bad) > 10:
        lines.append(f"(+{len(bad) - 10} more)")
    parent = stacked_on(ctx.root, ctx.branch, ctx.base, bad) if base == ctx.base else ""
    if parent:
        lines.append(f"This branch was created from {parent}, which is not merged into {ctx.base}. If its files are the ones above, "
                     f"add the line `Base: {parent}` under `# Plan:` in {plan.relative_to(ctx.root).as_posix()}, or merge it first.")
    lines.append('(log: nt decide --topic scope --text "<path>: <why>")')
    return Res("FAIL", detail="\n".join(lines))


STAGE_FN = {
    "format": lambda c: stage_ruff(c, "format"),
    "lint": lambda c: stage_ruff(c, "lint"),
    "typecheck": stage_typecheck,
    "tests": stage_tests,
    "integrity": stage_integrity,
    "diff-cover": stage_diffcover,
    "scope": stage_scope,
}


# ---------------------------------------------------------------- stage selection
def parse_stages(raw, src: str, fail) -> list[str]:
    out = []
    for name in ak.as_list(raw):
        name = ALIAS.get(name, name)
        if name not in ALL_STAGES:
            fail(f"verify: unknown stage '{name}' in {src} (choose from: {', '.join(ALL_STAGES)})")
        out.append(name)
    return out


def select(ctx: Ctx, fail) -> tuple[list[str], str]:
    a = ctx.args
    if a.stages is not None:
        sel = parse_stages(a.stages, "--stages", fail)
        if not sel:
            fail(f"verify: --stages needs at least one of: {', '.join(ALL_STAGES)}")
        return sel, "--stages"
    key = "hook_stages" if ctx.mode == "hook" else "push_stages" if ctx.mode == "push" else ""
    if key:
        v = ctx.cfg.section("verify")
        src = f"verify.{key}" if v.get(key) is not None else f"guards.{key}"
        sel = parse_stages(ctx.cfg.verify(key), src, fail)
        if sel:
            return sel, src
        if ctx.mode == "hook":
            return list(HOOK_DEFAULT), "default Stop stages"
    return list(ALL_STAGES), ""


# ---------------------------------------------------------------- the Stop hook's memory
STOP_STATE = Path(".agentkit") / "state" / "stop.json"  # {"pass": fingerprint of the last PASS, "seen": findings blocked on}
AGENT_TASKS = ("subagent", "workflow", "teammate")


def agents_working(raw: str, root: Path) -> bool:
    """Subagents are still changing the tree, so there is nothing to judge yet. Claude Code lists what runs in
    `background_tasks`; an older version does not, and then the wave file of wave.py tells."""
    try:
        tasks = json.loads(raw).get("background_tasks")
    except (ValueError, AttributeError):
        tasks = None
    if isinstance(tasks, list):
        return any(isinstance(t, dict) and t.get("type") in AGENT_TASKS for t in tasks)
    return bool(running_steps(root.as_posix()))


def fingerprint(ctx: Ctx, selected: list[str]) -> str:
    """Changes when a file the stages read changes: HEAD, the changed files, the config, the plan and the decisions."""
    tasks, slug = ctx.cfg.notes_dir() / "tasks", ak.slug(ctx.branch or "detached")
    files = [ctx.root / f for f in ctx.changed] + [ctx.root / ".agentkit.json", tasks / f"{slug}.md", tasks / f"{slug}.plan.md",
                                                   ctx.cfg.notes_dir() / "decisions.md"]
    parts = [ctx.branch, ctx.base, *ak.git_lines(["rev-parse", "HEAD", *([ctx.base] if ctx.base else [])], ctx.root), *selected]
    for f in files:
        try:
            st = f.stat()
            parts.append(f"{f.as_posix()}:{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            parts.append(f"{f.as_posix()}:gone")
    return hashlib.sha256("\n".join(parts).encode("utf-8", "replace")).hexdigest()


def new_findings(ctx: Ctx, rows: list[tuple[str, Res]]) -> bool:
    """True when a failing stage reports something the hook has not blocked on yet; remembers what it reports now."""
    lines = {f"{ctx.branch}|{stage}|{re.sub(r'[0-9]+', '#', x.strip())}"[:240]
             for stage, res in rows if res.status == "FAIL" for x in (res.detail or res.note or "failed").splitlines() if x.strip()}
    state = load_json(ctx.root / STOP_STATE)
    seen = [x for x in state.get("seen") or [] if isinstance(x, str)]
    fresh = lines - set(seen)
    if fresh:
        save_stop(ctx.root, {"seen": [*seen, *sorted(fresh)][-1000:]})
    return bool(fresh)


def save_stop(root: Path, state: dict) -> None:
    try:
        write_state(root / STOP_STATE, json.dumps(state, indent=1, ensure_ascii=False) + "\n")
    except OSError:
        pass  # a read-only checkout: the hook then judges every stop


# ---------------------------------------------------------------- modes
def imports_settled(file: Path, root: Path) -> bool:
    """Every absolute import of `file` can be placed: standard library, installed, or a module that exists in the repository.

    ruff sorts an import it cannot find as third-party. A test written before its module would be re-sorted that way, and be
    wrong as soon as the module exists.
    """
    try:
        tree = ast.parse(read(file))
    except (SyntaxError, ValueError):
        return False
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and not n.level and n.module]
    site_dirs = [d for v in (".venv", "venv") for pat in ("Lib/site-packages", "lib/python*/site-packages") for d in (root / v).glob(pat)]

    def settled(name: str) -> bool:
        top, rel = name.split(".")[0], name.replace(".", "/")
        for src in (root, root / "src"):
            if (src / top).is_dir() or (src / f"{top}.py").is_file():
                return (src / rel).is_dir() or (src / f"{rel}.py").is_file()
        if top in getattr(sys, "stdlib_module_names", ()) or any(next(d.glob(pat), None) for d in site_dirs for pat in (top, f"{top}.*")):
            return True
        try:
            return importlib.util.find_spec(top) is not None
        except (ImportError, ValueError):
            return False

    return all(settled(n) for n in dict.fromkeys(names))


def edit_mode(arg: str) -> int:
    """PostToolUse: ruff check --fix and ruff format on the one .py file just edited, if it is in this repository.

    Half-done work is left alone, for `vf` to judge: an import nothing uses yet, and the order of imports ruff cannot place.
    """
    raw = sys.stdin.read() if arg == "-" else ""
    file = arg
    if arg == "-":
        try:
            file = str((json.loads(raw).get("tool_input") or {}).get("file_path") or "")
        except (ValueError, AttributeError):
            file = ""
    file = ak.native_path(file) if file else ""
    if not file.endswith(".py"):
        return 0
    root = ak.repo_root()
    if root is None or not Path(file).is_file() or not ak.in_repo(file, root):
        return 0
    cfg = ak.Cfg(root, warn=False)
    on = {k: not (cfg.verify(k, "auto") is False or ak.is_off(cfg.verify(k, "auto")) or cfg.is_null(k)) for k in ("lint", "format")}
    if not any(on.values()):
        return 0
    for k, word in (("lint", "check"), ("format", "format")):
        v = cfg.verify(k, "auto")
        custom = on[k] and isinstance(v, str) and v.strip() and v.strip().lower() != "auto"
        if custom and not (cfg.explicit("ruff_cmd") and re.search(rf"\bruff(\.exe)?\s+{word}\b", v)):
            return 0  # a user command replaces ruff: not ours to run on one file, unless ruff_cmd says which ruff it is
    ruff = str(cfg.verify("ruff_cmd", "ruff")).split() or ["ruff"]
    if not (ak.resolve_exe(ruff[0]) or ak.has_tool(ruff[0])):
        if not (required(cfg, "lint", "ruff_cmd") or required(cfg, "format", "ruff_cmd")):
            return 0  # auto: no ruff here, nothing to run
        say(f"{ruff[0]} not found: install it, or set {switch_name(cfg, 'lint')} to false in .agentkit.json to skip this stage")
        return 2
    later = ["F401"] if imports_settled(Path(file), root) else ["F401", "I001"]
    rc, out = 0, ""
    if on["lint"]:
        rc, out = ak.run_argv([*ruff, "check", "--fix", "--quiet", "--force-exclude", "--output-format", "concise",
                               "--extend-unfixable", ",".join(later), *RUFF_EXCLUDE, file], root)
    if on["format"]:
        ak.run_argv([*ruff, "format", "--quiet", "--force-exclude", *RUFF_EXCLUDE, file], root)
    left = [x for x in out.splitlines() if x.strip() and not re.search(rf":\d+: ({'|'.join(later)}) ", x)]
    if rc != 0 and (left or not out.strip()):
        say(f"ruff left problems in {file}:", *left[-MAX_LINES:])
        return 2
    return 0


def describe(ctx: Ctx, stage: str) -> tuple[str, str]:
    off = disabled(ctx, stage)
    if off:
        return "-", off
    cmd = custom_cmd(ctx, stage)
    if cmd:
        return cmd, f"set in {switch_name(ctx.cfg, stage)}"
    det = ctx.detected.get(stage)
    if det and stage in ("format", "lint", "typecheck", "tests"):
        return det
    if stage in ("format", "lint"):
        return " ".join(ruff_argv(ctx, stage, ["."])), "default: ruff"
    if stage == "tests":
        return " ".join([*ctx.tool("pytest_cmd", "pytest"), *cov_args(ctx)]), "default: pytest"
    if stage == "diff-cover":
        return " ".join([*ctx.tool("diff_cover_cmd", "diff-cover"), ctx.xml, f"--compare-branch={ctx.base or '<base>'}",
                         f"--fail-under={ctx.cfg.verify('fail_under', 90)}"]), "default: diff-cover"
    if stage == "typecheck":
        return "-", "not detected"
    return "(built in)", "default"


def build_parser() -> argparse.ArgumentParser:
    class Parser(argparse.ArgumentParser):
        def error(self, message: str) -> None:  # a usage error must exit 1, never 2 (2 blocks a Stop hook)
            say(message)
            self.print_usage(sys.stderr)
            sys.exit(1)

    ap = Parser(prog="verify.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hook", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--edit", nargs="?", const="-", metavar="FILE")
    ap.add_argument("--stages", "--only", dest="stages", metavar="LIST")
    ap.add_argument("--affected", action="store_true")
    ap.add_argument("--detect", action="store_true")
    ap.add_argument("--since", metavar="REV", help="integrity: also judge the test changes committed after REV (default: HEAD)")
    ap.add_argument("--no-guard", action="store_true", help="skip the integrity stage")
    ap.add_argument("--print-migrated-config", action="store_true", help="print the verify block equal to the current config")
    return ap


def main(argv: list[str] | None = None) -> int:
    ak.utf8_stdio()
    a = build_parser().parse_args(argv)
    a.notes = []
    if a.edit:
        return edit_mode(a.edit)
    if a.print_migrated_config:  # prints JSON to stdout; writes nothing
        root = ak.repo_root() or Path.cwd()
        print(json.dumps({"verify": ak.Cfg(root, warn=False).migrated_verify()}, indent=2, ensure_ascii=False))
        return 0
    mode = "hook" if a.hook else "push" if a.push else "cli"
    raw_in = sys.stdin.read() if mode == "hook" and not sys.stdin.isatty() else ""
    stop_active = bool(STOP_RE.search(raw_in))
    # exit codes: a hook blocks with 2, except when it already blocked once in this chain (stop_hook_active)
    fail_rc = (0 if stop_active else 2) if mode == "hook" else 1

    def fail(msg: str) -> None:
        say(msg)
        raise Abort(fail_rc)

    try:
        if not ak.in_git_repo():
            if mode == "hook":
                return 0
            fail("verify: not inside a git repository")
        root = ak.repo_root() or Path.cwd()
        cfg = ak.Cfg(root)
        ctx = Ctx(root, cfg, mode, a)
        selected, src = select(ctx, fail)
        ctx.selected = selected
        if a.detect:
            say(*cfg.warnings)
            for st in selected:
                cmd, why = describe(ctx, st)
                found = cmd in ("-", "(built in)") or ak.has_tool(cmd.split()[0]) or (
                    st == "tests" and cmd.split()[0] == "pytest" and ak.has_tool("python -m pytest"))
                bad = "" if found else "  [tool not installed]"
                print(f"{st:10} {cmd:40} ({why}){bad}")
            return 0
        if mode == "hook" and agents_working(raw_in, root):
            return 0
        ctx.changed = changed_files(root, ctx.base, ctx.ignores)
        mark = ""
        if mode == "hook":
            mark = fingerprint(ctx, selected)
            if not ctx.changed or load_json(root / STOP_STATE).get("pass") == mark:
                return 0
        say(*cfg.warnings)
        rc = run_all(ctx, selected, src, stop_active, fail_rc)
        if mark and rc == 0 and not ctx.failed:
            save_stop(root, {"pass": mark})
        return rc
    except Abort as e:
        return e.rc


def run_all(ctx: Ctx, selected: list[str], src: str, stop_active: bool, fail_rc: int) -> int:
    rows: list[tuple[str, Res]] = []
    failed = False
    warned = False
    ran = False  # a stage that runs the project's own checks gave a result
    for stage in ALL_STAGES:
        off = disabled(ctx, stage)
        if off:
            res = Res("SKIP", off)
        elif stage not in selected:
            res = Res("SKIP", f"not selected ({src})")
        else:
            res = STAGE_FN[stage](ctx)
            if res.status == "WARN" and ctx.mode == "hook":
                res.status = "FAIL"  # the Stop hook blocks once on test changes; the agent must tell the user
            if res.status == "WARN" and ctx.mode == "push":
                res.status = "PASS"  # pre-push only reports them
        rows.append((stage, res))
        ran |= stage in PROJECT_STAGES and (res.status in ("PASS", "FAIL") or res.note == NO_AFFECTED)
        failed |= res.status == "FAIL"
        warned |= res.status == "WARN"
    ctx.failed = failed
    for stage, res in rows:
        if res.status == "SKIP" and stage in QUIET and not res.unchecked:
            continue
        say(f"{stage:<11} {res.status:<5} {res.note}".rstrip())
    for stage, res in rows:
        if res.status not in ("FAIL", "WARN") and not (stage == "integrity" and res.detail):
            continue
        lines = [x.rstrip("\r") for x in res.detail.rstrip("\n").split("\n")] if res.detail else []
        title = "integrity (report these to the user; do not hide them)" if stage == "integrity" else stage
        say(f"--- {title}", *(lines[:MAX_LINES] if stage in HEAD_FIRST else lines[-MAX_LINES:]))
    say(*ctx.args.notes)
    # a hook must not block on a repository without checks; --stages, or lint and tests switched off, is the user's choice;
    # any other plain run in which no check ran must not be called a PASS
    chosen = ctx.args.stages is not None or (disabled(ctx, "lint") and disabled(ctx, "tests"))
    if not failed and not ran and ctx.mode == "cli" and not chosen:
        say("VERDICT: NOTHING VERIFIED (exit 2) - no lint, typecheck or test command ran. Tell the user; consider setting "
            "commands under verify in .agentkit.json.")
        return 2
    tag = " (affected only)" if ctx.args.affected and ctx.narrow else ""
    gaps = [stage for stage, res in rows if res.unchecked]
    gap = f"NOT CHECKED: {', '.join(gaps)} (reason above; tell the user)" if gaps else ""
    if not failed and not warned:
        say(f"VERDICT: PASS (exit 0){tag}" + (f" - {gap}" if gap else ""))
        return 0
    if not failed:
        say(f"VERDICT: PASS WITH TEST CHANGES (exit 2){tag} - get the user's OK on the changes above before reporting done."
            + (f" {gap}" if gap else ""))
        return 2
    if stop_active:
        say("VERDICT: FAIL (exit 0, not blocking: stop_hook_active is true, this stop was already blocked once) - "
            "report the failing stage to the user")
        return 0
    if ctx.mode == "hook" and not new_findings(ctx, rows):
        say("VERDICT: FAIL (exit 0, not blocking: every finding above was reported at an earlier stop) - it still has to be fixed "
            "before the work is done")
        return 0
    say(f"VERDICT: FAIL (exit {fail_rc}) - fix the failing stage above and re-run verify.py")
    return fail_rc


if __name__ == "__main__":
    sys.exit(main())
