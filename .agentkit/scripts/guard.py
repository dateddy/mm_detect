#!/usr/bin/env python3
"""guard.py - the logic behind the agent-kit guards. Stdlib only, Python 3.9+.

  guard.py bash [COMMAND...]     judge a shell command (git rules); no arguments = Claude Code PreToolUse JSON on stdin
                                 (tool_name "PowerShell": the command is read as PowerShell)
  guard.py edit [PATH]           judge a file edit (writes outside the repo); no argument = PreToolUse JSON on stdin
  guard.py stats                 what the guards asked and blocked in this repository so far

Exit-code convention: see scripts/guard-git.sh (hook mode: 0 allow/ask, 2 BLOCK; argument mode: 0 allow/ask, 1 BLOCK).
stdout carries nothing but the "ask" JSON; every other message goes to stderr.
"""
from __future__ import annotations

import fnmatch
import glob
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional, Tuple

SEP = "\x1f"  # command separator inside a token list; same character as the bash version


Tok = Tuple[str, str]  # (kind, text); kind: word | op | redir | redir_in | dup


def lex(s: str) -> list[Tok]:
    """Quote-aware tokens of s. Kinds: word; op (&& || ; | |& & newline ( ) backtick, text kept);
    redir (> >> >| >& 2> 2>> &> &>>: its target is the next word token); redir_in (< << <<<);
    dup (2>&1, >&2: fd duplication, no file target, not a separator);
    heredoc (the body of a `<<WORD` that is closed: text the command reads, not commands; it stands before the newline op)."""
    toks: list[Tok] = []
    cur: list[str] = []
    q = ""
    have = False
    i, n = 0, len(s)
    line0 = 0  # index in toks where the current command line starts

    def flush() -> None:
        nonlocal cur, have
        if have:
            toks.append(("word", "".join(cur)))
        cur, have = [], False

    while i < n:
        c = s[i]
        if q:
            if c == q:
                q = ""
            elif q == '"' and c == "\\" and i + 1 < n:
                i += 1
                if s[i] != "\n":  # backslash and newline: the line goes on
                    cur.append(s[i])
            else:
                cur.append(c)
        elif c in "'\"":
            q, have = c, True
        elif c == "\\":
            if s[i + 1:i + 3] == "\r\n":
                i += 2
            elif i + 1 < n:
                i += 1
                if s[i] != "\n":
                    cur.append(s[i])
                    have = True
        elif c in " \t":
            flush()
        elif c == "\n":
            flush()
            marks = [t[1] for k, t in enumerate(toks) if k > line0 and t[0] == "word" and toks[k - 1] == ("redir_in", "<<")]
            for mark in marks:
                body, end = heredoc_body(s, i + 1, mark)
                if end < 0:  # never closed: `$((1<<2))`, or half a command. Read on as usual
                    break
                toks.append(("heredoc", body))
                i = end
            toks.append(("op", c))
            line0 = len(toks)
        elif c in ";()`":
            flush()
            toks.append(("op", c))
        elif c == ">" or (c == "&" and s[i + 1:i + 2] == ">"):
            fd = "".join(cur) if have and "".join(cur).isdigit() and c == ">" else ""
            if fd:
                cur, have = [], False
            else:
                flush()
            op = fd + c
            if c == "&":  # &> and &>>
                i += 1
                op += ">"
            if s[i + 1:i + 2] == ">":
                i += 1
                op += ">"
            elif s[i + 1:i + 2] == "|" and not c == "&":
                i += 1
                op += "|"
            elif s[i + 1:i + 2] == "&" and c == ">":
                m = re.match(r"&(\d+|-)", s[i + 1:])
                if m:  # >&2, 2>&1, >&-: duplicate or close an fd
                    i += len(m.group(0))
                    toks.append(("dup", op + m.group(0)))
                    i += 1
                    continue
                i += 1
                op += "&"
            toks.append(("redir", op))
        elif c == "<":
            flush()
            op = "<"
            while s[i + 1:i + 2] == "<" and len(op) < 3:
                i += 1
                op += "<"
            toks.append(("redir_in", op))
        elif c in "&|":
            flush()
            nxt = s[i + 1:i + 2]
            if nxt == c:
                i += 1
                toks.append(("op", c + c))
            elif c == "|" and nxt == "&":
                i += 1
                toks.append(("op", "|&"))
            else:
                toks.append(("op", c))
        else:
            cur.append(c)
            have = True
        i += 1
    flush()
    return toks


def heredoc_body(s: str, start: int, mark: str) -> tuple[str, int]:
    """(body, index of the newline that ends the closing line, or len(s)) of a heredoc whose body starts at `start`;
    ("", -1) when no line closes it. A mark that starts with "-" is `<<-WORD`: leading tabs do not count."""
    dash = mark.startswith("-")
    word = mark[1:] if dash else mark
    pos = start
    while word and pos < len(s):
        nl = s.find("\n", pos)
        end = len(s) if nl == -1 else nl
        line = s[pos:end].rstrip("\r")
        if (line.lstrip("\t") if dash else line) == word:
            return s[start:pos], end
        pos = end + 1
    return "", -1


def lex_ps(s: str) -> list[Tok]:
    """Tokens of a PowerShell command line, same kinds as lex(). The backslash is an ordinary character and the backtick
    escapes; a comma separates words like a space does; braces separate commands; here-strings are one word; comments go."""
    toks: list[Tok] = []
    cur: list[str] = []
    have = False
    i, n = 0, len(s)

    def flush() -> None:
        nonlocal cur, have
        if have:
            toks.append(("word", "".join(cur)))
        cur, have = [], False

    while i < n:
        c, nxt = s[i], s[i + 1:i + 2]
        if c == "`":
            if nxt == "\n":  # line continuation
                flush()
            elif nxt:
                cur.append(nxt)
                have = True
            i += 2
        elif c == "@" and nxt in ("'", '"') and nxt and not have:
            start = s.find("\n", i)
            end = s.find("\n" + nxt + "@", i)
            if start == -1 or end == -1:
                i += 1
                continue
            toks.append(("word", s[start + 1:end]))
            i = end + 3
        elif c in "'\"":
            have = True
            i += 1
            while i < n:
                if s[i] == c:
                    if s[i + 1:i + 2] != c:  # a doubled quote is a quote
                        break
                    i += 1
                elif s[i] == "`" and c == '"' and i + 1 < n:
                    i += 1
                cur.append(s[i])
                i += 1
            i += 1
        elif c == "#" and not have:
            end = s.find("\n", i)
            i = n if end == -1 else end
        elif c == "<" and nxt == "#":
            end = s.find("#>", i)
            i = n if end == -1 else end + 2
        elif c == "$" and nxt == "{":
            end = s.find("}", i)
            end = n - 1 if end == -1 else end
            cur.append("$" + s[i + 2:end])
            have = True
            i = end + 1
        elif c in " \t\r,":
            flush()
            i += 1
        elif c == ">":
            fd = "".join(cur) if have and ("".join(cur).isdigit() or cur == ["*"]) else ""
            if fd:
                cur, have = [], False
            else:
                flush()
            m = re.match(r">&\d", s[i:])
            if m:
                toks.append(("dup", fd + m.group(0)))
                i += 3
            else:
                op = ">>" if nxt == ">" else ">"
                toks.append(("redir", fd + op))
                i += len(op)
        elif c in "&|":
            flush()
            toks.append(("op", c + c if nxt == c else c))
            i += 2 if nxt == c else 1
        elif c in ";\n(){}":
            flush()
            toks.append(("op", c))
            i += 1
        else:
            cur.append(c)
            have = True
            i += 1
    flush()
    return toks


def tokenize(s: str) -> list[str]:
    """Quote-aware words of s, with SEP between commands (&& || ; | & newline ( ) and backtick).

    A projection of lex(): operators become SEP (|& is two), redirect operators stay as words, fd duplications are dropped.
    """
    out: list[str] = []
    for kind, text in lex(s):
        if kind == "op":
            out.extend([SEP, SEP] if text == "|&" else [SEP])
        elif kind not in ("dup", "heredoc"):
            out.append(text)
    return out


def seg_ops(s: str, ps: bool = False) -> list[tuple[list[str], list[tuple[str, str]], str]]:
    """Segments of s as (words, redirects [(op, target)], operator that ends the segment, "" for the last).
    ps: s is PowerShell.

    Output redirects leave `words` and become (op, target); an input redirect's target stays a word; the body of a heredoc
    becomes ("<<", body). Empty segments are dropped.
    """
    out: list[tuple[list[str], list[tuple[str, str]], str]] = []
    words: list[str] = []
    redirs: list[tuple[str, str]] = []
    pending = ""  # output redirect operator waiting for its target
    here_string = False

    def close(op: str) -> None:
        nonlocal words, redirs, pending
        if pending:
            redirs.append((pending, ""))
            pending = ""
        if words or redirs:
            out.append((words, redirs, op))
        words, redirs = [], []

    for kind, text in lex_ps(s) if ps else lex(s):
        if kind == "op":
            close(text)
        elif kind == "redir":
            if pending:
                redirs.append((pending, ""))
            pending = text
        elif kind == "heredoc":
            redirs.append(("<<", text))
        elif kind == "redir_in":
            here_string = text == "<<<"
        elif kind == "word":
            if here_string:  # `bash <<< "commands"`: read like the body of a heredoc
                redirs.append(("<<", text))
                here_string = False
            elif pending:
                redirs.append((pending, text))
                pending = ""
            else:
                words.append(text)
    close("")
    return out


def segments(toks: list[str]) -> list[list[str]]:
    """Split a token list on SEP; empty segments are dropped."""
    out: list[list[str]] = []
    seg: list[str] = []
    for t in toks + [SEP]:
        if t == SEP:
            if seg:
                out.append(seg)
            seg = []
        else:
            seg.append(t)
    return out


# ---------------------------------------------------------------- git and config (lib.sh parity)
DEFAULT_PROTECTED = "main\nmaster\ndevelop\nrelease/*"  # same default as protected_list() in lib.sh


def git(args: list[str], cwd: Optional[str] = None) -> tuple[int, str]:
    """Run git; (returncode, stdout without trailing newlines). 127 when git is not installed."""
    try:
        p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except OSError:
        return 127, ""
    return p.returncode, p.stdout.rstrip("\n")


def current_branch(dir: Optional[str] = None) -> str:
    """Short branch name of HEAD (of `git -C dir` when given); "" when detached or not a repo."""
    rc, out = git((["-C", dir] if dir else []) + ["symbolic-ref", "--quiet", "--short", "HEAD"])
    return out if rc == 0 else ""


def branch_exists(name: str, cwd: Optional[str] = None) -> bool:
    return git(["rev-parse", "--verify", "-q", f"refs/heads/{name}"], cwd)[0] == 0


class _Num(float):
    """A JSON float that remembers its literal: jq 1.7 prints 1.0 and 1E+3 the way they were written."""

    def __new__(cls, lit: str) -> "_Num":
        self = super().__new__(cls, lit)
        self.lit = lit
        return self


def _jq_tostring(v: Any) -> str:
    """jq's tostring: strings as is, everything else as compact JSON."""
    if isinstance(v, str):
        return v
    if isinstance(v, _Num):
        return v.lit
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False)


class Config:
    """Values of <repo>/.agentkit.json with the semantics of cfg() in lib.sh.

    `warning` is set when the file exists but jq -e would reject it (not JSON, empty, null or false);
    the defaults are used then.
    """

    def __init__(self, data: Any = None, warning: str = "") -> None:
        self.data = data
        self.warning = warning

    @classmethod
    def from_file(cls, path: str) -> "Config":
        if not os.path.isfile(path):
            return cls()
        try:
            with open(path, encoding="utf-8-sig") as f:
                data = json.load(f, parse_float=_Num)
        except (OSError, ValueError):
            data = None
        if data is None or data is False:
            return cls(warning=f"WARN: {path} is not valid JSON; using defaults")
        return cls(data)

    def cfg(self, path: str, default: str = "") -> str:
        """Scalar as text, array one element per line; the default when the key is absent, null or empty."""
        v: Any = self.data
        for key in path.split("."):
            if not isinstance(v, dict):
                return default
            v = v.get(key)
            if v is None:
                return default
        text = "\n".join(_jq_tostring(x) for x in v) if isinstance(v, list) else _jq_tostring(v)
        text = text.replace("\r", "").rstrip("\n")
        return text or default

    def cfg_list(self, path: str, default: list[str]) -> list[str]:
        """The JSON array at path as a list of strings (an explicit empty list stays empty); the default when it is not an array."""
        v: Any = self.data
        for key in path.split("."):
            if not isinstance(v, dict):
                return list(default)
            v = v.get(key)
        return [_jq_tostring(x) for x in v] if isinstance(v, list) else list(default)

    def protected_patterns(self) -> list[str]:
        lst = self.cfg("git.protected_branches", "") or DEFAULT_PROTECTED
        return [p for p in lst.split("\n") if p]

    def is_protected(self, branch: str) -> bool:
        return any(glob_match(p, branch) for p in self.protected_patterns())


def load_config(cwd: Optional[str] = None, root: Optional[str] = None) -> Config:
    """Config of the repo around cwd (else cwd itself), like AK_ROOT in lib.sh; root skips the lookup. The WARN goes to stderr here."""
    if root is None:
        rc, top = git(["rev-parse", "--show-toplevel"], cwd=cwd)
        root = top if rc == 0 and top else (cwd or os.getcwd())
    c = Config.from_file(root.rstrip("/\\") + "/.agentkit.json")  # "/" like the bash version; Windows accepts it
    if c.warning:
        _out(sys.stderr, c.warning + "\n")
    return c


_POSIX_CLASSES = {
    "alpha": "a-zA-Z", "digit": "0-9", "alnum": "a-zA-Z0-9", "upper": "A-Z", "lower": "a-z",
    "space": " \\t\\n\\r\\f\\v", "blank": " \\t", "punct": "!-/:-@\\[-`{-~", "xdigit": "0-9a-fA-F",
}


def _bracket(pattern: str, i: int) -> tuple[Optional[str], int]:
    """Translate the bash bracket expression that starts at pattern[i] == "[". (regex or None if unclosed, next index)."""
    n = len(pattern)
    j = i + 1
    neg = j < n and pattern[j] in "!^"
    if neg:
        j += 1
    items: list[tuple[str, str]] = []  # ("c", char) | ("k", regex class body)
    first = True
    while j < n and (pattern[j] != "]" or first):
        first = False
        if pattern[j] == "[" and pattern[j + 1:j + 2] == ":":
            end = pattern.find(":]", j + 2)
            name = pattern[j + 2:end] if end != -1 else ""
            if end != -1 and name in _POSIX_CLASSES:
                items.append(("k", _POSIX_CLASSES[name]))
                j = end + 2
                continue
        if pattern[j] == "\\" and j + 1 < n:
            j += 1
        items.append(("c", pattern[j]))
        j += 1
    if j >= n:
        return None, i + 1
    parts: list[str] = []
    k = 0
    while k < len(items):
        kind, val = items[k]
        if kind == "c" and k + 2 < len(items) and items[k + 1] == ("c", "-") and items[k + 2][0] == "c":
            hi = items[k + 2][1]
            if val <= hi:  # a reversed range matches nothing
                parts.append(re.escape(val) + "-" + re.escape(hi))
            k += 3
            continue
        parts.append(val if kind == "k" else re.escape(val))
        k += 1
    if not parts:
        return ("." if neg else "(?!)"), j + 1
    return "[" + ("^" if neg else "") + "".join(parts) + "]", j + 1


def glob_match(pattern: str, text: str) -> bool:
    """bash `case` glob: * ? [set] [!set] [^set] and backslash escapes. * also matches "/". Not fnmatch."""
    out: list[str] = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            out.append(".*")
        elif c == "?":
            out.append(".")
        elif c == "\\" and i + 1 < n:
            out.append(re.escape(pattern[i + 1]))
            i += 1
        elif c == "[":
            rx, nxt = _bracket(pattern, i)
            if rx is None:  # no closing bracket: a literal [
                out.append(re.escape(c))
            else:
                out.append(rx)
                i = nxt - 1
        else:
            out.append(re.escape(c))
        i += 1
    try:
        return re.fullmatch("".join(out), text, re.S) is not None
    except re.error:
        return False


# ---------------------------------------------------------------- decisions and the command walker
MAX_DEPTH = 3  # how many levels of `bash -c` / `eval` are looked into

_ENV_ASSIGN = re.compile(r"[A-Za-z_].*=", re.S)
_SKIP_WORDS = frozenset(("env", "command", "exec", "nohup", "time", "sudo",
                         "do", "then", "else", "elif", "if", "while", "until", "!", "{"))  # and the words that open a shell block
# programs that run the command after their own options -> (options with a value, words of their own before the command)
_WRAPPERS: dict[str, tuple[str, int]] = {
    "sudo": ("ugpCDhrtT", 0), "env": ("uCS", 0), "nohup": ("", 0), "time": ("fo", 0), "exec": ("a", 0), "command": ("", 0),
    "timeout": ("sk", 1), "nice": ("n", 0), "ionice": ("cnp", 0), "stdbuf": ("ioe", 0), "setsid": ("", 0), "watch": ("n", 0),
    "xargs": ("InPdLsaE", 0), "caffeinate": ("t", 0), "unbuffer": ("", 0), "winpty": ("", 0), "chronic": ("", 0), "coproc": ("", 0),
    "busybox": ("", 0),
}
_SHELLS = frozenset(("bash", "sh", "zsh", "dash"))
_SHELL_C_FLAG = re.compile(r"-[A-Za-z].*c", re.S)  # -lc, -ec, ... (plain -c is tested separately)
_GIT_SKIP2 = frozenset(("-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix"))


class Decision:
    """What a rule decided: kind is "allow", "ask" or "block"; message is shown to the model or the user; grant is the
    approval (`push:main`, `write:C:/x/y`) that answers an ask in advance, "" when nothing can."""

    def __init__(self, kind: str, message: str = "", grant: str = "") -> None:
        self.kind = kind
        self.message = message
        self.grant = grant

    def __repr__(self) -> str:
        return f"Decision({self.kind!r}, {self.message!r})"


ALLOW = Decision("allow")


class Judge:
    """Walks a command line and collects the decisions of the rules.

    `branch` is the branch later segments are judged on; `git switch/checkout` earlier in the same
    command line moves it. The first block wins, then the first ask (see decision()). Variables that the command line
    itself sets (`S=/tmp/x; cmd > $S/log`, `for f in a b`) are followed.
    session: the Claude Code session, whose approvals count; shared: the caller is one of several agents in this work tree.
    """

    def __init__(self, cfg: Config, branch: str, cwd: Optional[str] = None, session: str = "", shared: bool = False) -> None:
        self.session, self.shared = session, shared
        self.hooks_env = ""  # an exported variable that switches the git hooks off
        self.vars: dict[str, list[Optional[str]]] = {}  # name -> every value it was given; None: one the guard cannot tell
        self.pipefail = False
        self.errexit = False
        self.unjudged = False
        self._grants: Optional[list[str]] = None
        self.cfg = cfg
        self.branch = branch
        self.cwd0 = cwd or os.getcwd()  # where the command starts; `cd <literal>` moves self.cwd
        self.cwd = self.cwd0
        self.cwd_known = True
        self._repo: Optional[RepoInfo] = None
        self.left: list[str] = []  # the branches this command line has switched away from, the last one at the end
        self._branch_dir = self.cwd0  # the directory whose repository self.branch belongs to
        self._rules: Optional[FsRules] = None
        self.first_block: Optional[Decision] = None
        self.first_ask: Optional[Decision] = None

    def record(self, d: Decision) -> None:
        if d.kind == "block" and self.first_block is None:
            self.first_block = d
        elif d.kind == "ask" and self.first_ask is None and not self.granted(d.grant):
            self.first_ask = d

    def granted(self, grant: str) -> bool:
        """The user has approved this in advance (Approvals)."""
        if not grant:
            return False
        if self._grants is None:
            self._grants = load_grants(self.repo().top, self.session)
        return grant_covers(self._grants, grant, self.repo().top)

    def decision(self) -> Decision:
        return self.first_block or self.first_ask or ALLOW

    # rules (functions below); tests replace these three to record how they are called
    def rule_merge(self, b: str, args: list[str]) -> None:
        self.record(guard_merge(self.cfg, b, args))

    def rule_commit(self, b: str) -> None:
        self.record(guard_commit(self.cfg, b))

    def rule_push(self, b: str, args: list[str]) -> None:
        self.record(guard_push(self.cfg, b, args))

    def scan(self, cmd: str, depth: int, ps: bool = False) -> None:
        """Judge every command in cmd, in order; ps: cmd is PowerShell."""
        if depth > MAX_DEPTH:
            if _RELEVANT.search(cmd):
                self.record(Decision("ask", f"Commands nested more than {MAX_DEPTH} levels deep (bash -c, eval): the guard does not look into them."))
            return
        segs = seg_ops(cmd, ps)
        errexit, pipefail = self.errexit, self.pipefail
        for k, (words, redirs, op) in enumerate(segs):
            if ps:
                raw = [self.ps_expand(w) for w in words]
                self.ps_assign(words, raw)
                self.follow_verdict(segs, k)
                m = re.match(r"(?i)\$env:(\w+=.*)", "".join(words), re.S)
                if m and _HOOKS_OFF_ENV.match(m[1]):
                    self.hooks_env = m[1]
                if op == "|" and is_verify_command(ps_command(raw)) and not keeps_verdict(segs[k + 1:]):
                    self.record(guard_verify_pipe())
                self.check_segment(depth, ps_command(raw), op, [(o, self.ps_expand(t)) for o, t in redirs], ps)
                continue
            if words[:1] == ["set"] and "pipefail" in words:
                self.pipefail = True
            if op in ("|", "|&") and not (self.pipefail or keeps_verdict(segs[k + 1:])) and is_verify_command(strip_prefix(words)):
                self.record(guard_verify_pipe())
            self.follow_verdict(segs, k)
            w = strip_prefix(words)
            if op in ("|", "|&") and w[:1] in (["echo"], ["printf"]) and k + 1 < len(segs):
                reader = strip_prefix(segs[k + 1][0])
                if reader and _base(reader[0]) in _SHELLS and all(x.startswith("-") for x in reader[1:]):
                    self.scan(" ".join(x for x in w[1:] if not x.startswith("-")), depth + 1)
            if "xargs" in [_base(x) for x in words[:len(words) - len(w)]] and w and _base(w[0]) in _DESTRUCTIVE_PROGS:
                source = strip_prefix(segs[k - 1][0]) if k and segs[k - 1][2] == "|" else []
                if source and _base(source[0]) == "find":
                    self.check_find(source[1:])
                else:
                    self.record(_destructive(self.cfg, f"xargs {_base(w[0])}", "its targets come from a pipeline, which the guard cannot resolve"))
            bodies = [t for o, t in redirs if o == "<<"]
            if bodies:
                self.check_heredoc(depth, strip_prefix(words), bodies, strip_prefix(segs[k + 1][0]) if op == "|" and k + 1 < len(segs) else [])
                redirs = [r for r in redirs if r[0] != "<<"]
            if words[:1] and words[0] in ("export", "declare", "typeset"):
                self.hooks_env = next((x for x in words[1:] if _HOOKS_OFF_ENV.match(x)), self.hooks_env)
            following = " ".join(segs[k + 1][0]) if op == "(" and k + 1 < len(segs) else ""
            if self.assign(words, following):
                if redirs:
                    self.check_segment(depth, [], op, redirs)
                continue
            for values in self.combinations([*words, *(t for _, t in redirs)]):
                self.check_segment(depth, expand_words(words, values), op, [(o, expand_vars(t, values)) for o, t in redirs])

        if loses_verdict(statements(cmd, ps), ps, errexit, pipefail):
            self.record(guard_lost_verdict())

    def follow_verdict(self, segs: list, k: int) -> None:
        """`vf; git commit` commits whatever the verdict is. self.unjudged: a verify ran and nothing has looked at its exit code yet."""
        words, _, op = segs[k]
        if words[:1] == ["set"] and any(re.fullmatch(r"-[a-z]*e[a-z]*", x) for x in words[1:]):
            self.errexit = True
        w = strip_prefix(words)
        if runs_checks(words, w):
            end = k
            while segs[end][2] in ("|", "|&") and end + 1 < len(segs):
                end += 1
            self.unjudged = segs[end][2] == "||" or (segs[end][2] in (";", "\n", "&") and not self.errexit)
        elif self.unjudged and (w[:1] and w[0] in ("exit", "return", "[", "[[", "test") or any(re.search(r"(?i)\$\?|PIPESTATUS|\$LASTEXITCODE", x) for x in words)):
            self.unjudged = False

    # ---- variables the command line sets itself
    def set_var(self, name: str, value: Optional[str]) -> None:
        """Every value counts, not only the last one: `[ x ] && S=a || S=b` may leave either."""
        have = self.vars.setdefault(name, [])
        if value not in have:
            have.append(value)

    def value_of(self, text: str) -> Optional[str]:
        """text with the known variables and simple command substitutions replaced; None when something stays unknown."""
        for rx, val in ((_MKTEMP, tempfile.gettempdir().replace("\\", "/") + "/mktemp"), (_PWD, self.cwd if self.cwd_known else "")):
            m = rx.match(text)
            if m and val:
                text = val + text[m.end():]
        m = _CYGPATH.fullmatch(text)
        if m:
            text = m[2].replace("\\", "/")
        for values in self.combinations([text]):
            text = expand_vars(text, values)
            break
        return None if _has_variable(text) else text

    def assign(self, words: list[str], following: str) -> bool:
        """Follow NAME=value, export NAME=value, `for NAME in ...` and `read NAME`. True when the segment does nothing else.
        following: the words after `$(`, when the segment ends there (`S=$(mktemp -d)`)."""
        if words[:1] == ["for"] and len(words) > 2 and words[2] == "in":
            for w in words[3:] or [""]:
                self.set_var(words[1], self.value_of(w) if w else None)
            return True
        w = words[1:] if words and words[0] in ("export", "local", "declare", "typeset", "readonly") else words
        if strip_prefix(words)[:1] == ["read"]:
            for name in strip_prefix(words)[1:]:
                self.set_var(name, None)
            return True
        pairs = [_ASSIGN.match(x) for x in w if not x.startswith("-")]
        if not pairs or not all(pairs):
            return False
        for m in pairs:
            text = m[2]
            if text == "$" and following:
                text = f"$({following})"
            self.set_var(m[1], self.value_of(text))
        return True

    def combinations(self, texts: list[str]) -> list[dict[str, str]]:
        """The assignments under which a segment using these words is judged: one per value of a loop variable."""
        out: list[dict[str, str]] = [{}]
        for name in dict.fromkeys(m[1] or m[2] for t in texts for m in _VAR.finditer(t)):
            values = self.vars.get(name)
            if values is None:
                env = (self.cwd if self.cwd_known else "") if name == "PWD" else os.environ.get(name, "") if name in _KNOWN_ENV else ""
                values = [env.replace("\\", "/")] if env else [None]
            if None in values or len(values) * len(out) > _MAX_COMBINATIONS:
                continue  # stays a variable: the rules treat it as unresolved
            out = [{**c, name: str(v)} for c in out for v in values]
        return out

    def ps_assign(self, words: list[str], raw: list[str]) -> None:
        """$name = value of PowerShell, for a plain value."""
        m = re.fullmatch(r"\$(\w+)(=?)(.*)", words[0], re.S) if words else None
        if not m:
            return
        if m[2] and len(words) == 1:
            value: Optional[str] = self.ps_expand(m[3])
        elif not m[2] and len(words) > 1 and words[1] == "=":
            value = raw[2] if len(raw) == 3 else None
        else:
            return
        self.set_var("$" + m[1].lower(), None if value is None or not value or _has_variable(value) else value)

    def check_heredoc(self, depth: int, words: list[str], bodies: list[str], piped_to: list[str]) -> None:
        """The body of a heredoc is commands when a shell reads it. Code for another interpreter is only searched for protected files."""
        progs = [_base(w) for w in [*words, *piped_to]]
        for body in bodies:
            if _base((words or [""])[0]) in _SHELLS or _base((piped_to or [""])[0]) in _SHELLS:
                self.scan(body, depth + 1)
            elif any(p.startswith("python") or p in _INTERPRETERS for p in progs):
                self.check_code(body)

    def check_code(self, code: str) -> None:
        """Code for another interpreter: not parsed, only searched for protected files and the file of the approvals."""
        self.check_reads(re.findall(r"[^\s'\"`(),;=\[\]{}<>|]+", code), code=True)
        if APPROVALS in code.replace("\\", "/"):
            self.record(write_decision(f"{self.repo().top}/{APPROVALS}", self.repo(), self.cfg, self.rules()))

    def check_forged_hook(self, w: list[str]) -> None:
        """`plan.py hook` records approvals from the JSON Claude Code sends it: run by hand, the JSON is the agent's own."""
        ops = [_base(x) for x in w[1:] if not x.startswith("-")]
        if ops[:1] == ["plan-hook.sh"] or ops[:2] == ["plan.py", "hook"]:
            self.record(_block("BLOCK: only Claude Code runs the plan hook; it records what the user approved. "
                               "Ask with AskUserQuestion (header \"Approvals\")."))

    def ps_expand(self, word: str) -> str:
        """word with $env:NAME, $HOME and $PWD replaced where the guard knows the value."""
        def value(m: "re.Match[str]") -> str:
            if m[1]:
                return os.environ.get(m[1], m[0])
            if m[2].lower() == "home":
                return home_dir()
            return self.cwd if self.cwd_known else m[0]
        def own(m: "re.Match[str]") -> str:
            values = self.vars.get("$" + m[1].lower(), [None])
            return values[0] if len(values) == 1 and values[0] is not None else m[0]
        return re.sub(r"\$(\w+)\b(?!:)", own, re.sub(r"\$(?:env:(\w+)|(home|pwd)\b)", value, word, flags=re.I))

    def repo_branch(self) -> str:
        """The branch git commands are judged on: self.branch, looked up again when a `cd` went to another repository."""
        if self.cwd_known and self.cwd != self._branch_dir and os.path.isdir(self.cwd):
            if RepoInfo(self.cwd).top != RepoInfo(self._branch_dir).top:
                self.branch, self.left = current_branch(self.cwd), []
            self._branch_dir = self.cwd
        return self.branch

    def track_switch(self, sub: str, args: list[str]) -> None:
        """Move self.branch the way `git switch/checkout <args>` would."""
        new = target = ""
        detach = False
        k = 0
        while k < len(args):
            a = args[k]
            k += 1
            if a == "--":
                break
            if a in ("-b", "-B", "-c", "-C", "--create", "--force-create", "--orphan"):
                new = args[k] if k < len(args) else ""
                k += 1
            elif a in ("-d", "--detach"):
                detach = True
            elif a.startswith("-") and a != "-":
                pass
            elif not target:
                target = a
        where = self.cwd if self.cwd_known and os.path.isdir(self.cwd) else None  # not the directory the guard itself runs in
        back = 1 if target == "-" else int(target[3:-1]) if re.fullmatch(r"@\{-\d+\}", target) else 0  # `-` is short for `@{-1}`
        if back and not new and back <= len(self.left):  # a branch that this command line itself has left
            target = self.left[-back]
            detach = detach or not target
        elif back:
            target = git(["rev-parse", "--abbrev-ref", f"@{{-{back - len(self.left)}}}"], where)[1].strip() or target
        known = sub == "switch" or branch_exists(target, where)
        if new or detach or target and (known or git(["rev-parse", "--verify", "-q", target + "^{commit}"], where)[0] == 0):
            self.left.append(self.branch)
        if new:
            self.branch = new
        elif detach:
            self.branch = ""
        elif target and known:
            self.branch = target

    # ---- fs rules (1b): writes outside the repo, protected files, cd tracking
    def repo(self) -> "RepoInfo":
        if self._repo is None:
            self._repo = RepoInfo(self.cwd0)
        return self._repo

    def rules(self) -> "FsRules":
        if self._rules is None:
            self._rules = FsRules(self.cfg, self.repo())
        return self._rules

    def do_cd(self, args: list[str]) -> None:
        """Follow `cd <literal>`; a variable, `cd -` or a bare `cd` makes the cwd unknown until the next absolute cd."""
        target = next((a for a in args if not a.startswith("-") or a == "-"), "")
        if not target or target == "-" or _has_variable(target):
            self.cwd_known = False
        elif self.cwd_known or _anchored(target):
            self.cwd = resolve_path(target, self.cwd)
            self.cwd_known = True

    def check_target(self, target: str, label: str, destructive: bool) -> None:
        """A path a command writes or deletes. Unresolvable targets matter only for destructive commands (ask)."""
        if not target or target in _DEVICE_OK:
            return
        if _has_variable(target):
            # writing (not deleting) `known/dir/$name`: the directory tells enough
            known = re.split(r"[$`]", target)[0].rpartition("/")[0]
            if known and label not in _DESTRUCTIVE_PROGS and (self.cwd_known or _anchored(known)):
                self.record(write_decision(resolve_path(known + "/x", self.cwd), self.repo(), self.cfg, self.rules()))
            elif destructive:
                self.record(_destructive(self.cfg, label, f"its target has a variable the guard cannot resolve: {target}"))
            return
        if not self.cwd_known and not _anchored(target):
            if destructive:
                self.record(_destructive(self.cfg, label, f"its target '{target}' is relative to a directory the guard lost track of (cd with a variable or -)"))
            return
        self.record(write_decision(resolve_path(target, self.cwd), self.repo(), self.cfg, self.rules()))

    def check_lost(self, target: str, label: str) -> None:
        """A directory of the repo deleted with everything in it: ask when git could not bring all of it back."""
        if not target or _has_variable(target) or not (self.cwd_known or _anchored(target)) or destructive_policy(self.cfg) == "allow":
            return   # an unresolved target has been asked about in check_target
        full = os.path.join(self.cwd, _expand(target)).rstrip("/\\")
        lost: list[str] = []
        for p in sorted(glob.glob(full)) if any(c in target for c in _GLOB_CHARS) and not os.path.lexists(full) else [full]:
            path = resolve_path(p, self.cwd)
            if os.path.lexists(p) and not os.path.islink(p) and self.repo().common and self.repo().in_repo(path):
                lost += [x for x in unrecoverable(path) if x not in lost]
        if lost:
            more = f" (+{len(lost) - 3} more)" if len(lost) > 3 else ""
            self.record(_destructive(self.cfg, label, f"git cannot bring back {', '.join(lost[:3])}{more}", f"delete:{resolve_path(full, self.cwd)}"))

    def check_find(self, args: list[str]) -> None:
        """`find DIR ... -delete` (or -exec rm, | xargs rm): the directories count as deleted, narrowed by -name."""
        k = next((k for k, a in enumerate(args) if a.startswith("-") or a in ("(", "!")), len(args))
        names = [args[j + 1] for j, a in enumerate(args[:-1]) if a in ("-name", "-iname")]
        for start in args[:k] or ["."]:
            self.check_target(start if start.rstrip("/") not in (".", "") else f"{start.rstrip('/') or '/'}/x", "find", True)
            if "-empty" in args or _has_variable(start) or not (self.cwd_known or _anchored(start)) or destructive_policy(self.cfg) == "allow":
                continue
            path = resolve_path(start, self.cwd)
            if not os.path.isdir(path) or not self.repo().common or not self.repo().in_repo(path):
                continue
            lost = unrecoverable(path, whole=not names)
            if names:  # an entry that is a directory may hold a match; git names it from the root of the repository, and it may be path itself
                def matches(entry: str) -> bool:
                    name = entry.rsplit(" (", 1)[0]
                    folder = os.path.join(self.repo().top, name)
                    return (name.endswith("/") and holds(path if _cmp(path).startswith(_cmp(folder.rstrip("/"))) else folder, names)
                            or any(fnmatch.fnmatch(name.rstrip("/").rsplit("/", 1)[-1], n) for n in names))
                lost = [x for x in lost if matches(x)]
            if lost:
                more = f" (+{len(lost) - 3} more)" if len(lost) > 3 else ""
                self.record(_destructive(self.cfg, "find", f"git cannot bring back {', '.join(lost[:3])}{more}", f"delete:{path}"))

    def spellings(self, word: str) -> list[str]:
        """word, and what a shell makes of it: {a,b} written out, the files a wildcard matches, the path of git's rev:path."""
        m = re.fullmatch(r"([^{}]*)\{([^{}]*,[^{}]*)\}([^{}]*)", word)
        out = [m[1] + x + m[3] for x in m[2].split(",")] if m else [word]
        if word.startswith("-") and "=" in word:
            out.append(word.split("=", 1)[1])
        rev = re.fullmatch(r"[\w@{}^~./-]{2,}:([^/:].*)", word)
        if rev:
            out.append(rev[1])
        # a wildcard needs some letters of a name: the quotes are gone by now, and `grep ".*"` is no list of files
        if any(c in word for c in _GLOB_CHARS) and re.search(r"[A-Za-z_]{2}", word) and not _has_variable(word) and (self.cwd_known or _anchored(word)):
            out += itertools.islice(glob.iglob(os.path.join(self.cwd, _expand(word))), 200)
        return out

    def check_reads(self, words: list[str], code: bool = False) -> None:
        """Any word that resolves to a path matching fs.deny_read (and not fs.allow_read) is blocked. code: words of another language."""
        for word in words:
            if word.startswith("-") and "=" not in word:
                continue
            for c in [word] if code else self.spellings(word):
                if not c or not _pathlike(c) or _has_variable(c) or (not self.cwd_known and not _anchored(c)):
                    continue
                path = resolve_path(c, self.cwd)
                if self.rules().denies_read(path):
                    self.record(_block(f"BLOCK: reads a protected file: {path} (fs.deny_read). The user has to read it themselves, "
                                       "or take it out of fs.deny_read / add it to fs.allow_read."))
                    return

    def check_fs(self, w: list[str], i: int, redirs: list[tuple[str, str]], op: str = "") -> None:
        """The fs rules for the command that starts at w[i]; redirs are its output redirects; op ends the segment."""
        prog = _base(w[i])
        if prog == "cd":
            self.do_cd(w[i + 1:])
            return
        if prog in ("pushd", "popd"):
            self.cwd_known = False
            return
        if prog == "find" and ("-delete" in w or any(a in ("-exec", "-execdir", "-ok") and _base(x) in _DESTRUCTIVE_PROGS for a, x in zip(w, w[1:]))):
            self.check_find(w[i + 1:])
        for t, destructive in write_targets(prog, w[i + 1:]):
            self.check_target(t, prog, destructive)
            if prog == "rm" and any(a == "--recursive" or re.fullmatch(r"-[A-Za-z]*[rR][A-Za-z]*", a) for a in w[i + 1:]):
                self.check_lost(t, "rm -r")
        if op == "`" and prog in _DESTRUCTIVE_PROGS:  # the lexer cuts a command at a backtick: what follows is not seen
            self.record(_destructive(self.cfg, prog, "a command substitution (`...`) may supply its target, which the guard cannot resolve"))
        self.check_reads(w[i:] + [t for _, t in redirs])

    def check_fs_ps(self, words: list[str], redirs: list[tuple[str, str]], op: str = "") -> None:
        """check_fs for PowerShell: cmdlets and their aliases, paths with backslashes."""
        w = [x.replace("\\", "/") for x in words]
        prog = _base(w[0])
        if prog in _PS_CD:
            self.do_cd([x for x in w[1:] if not x.startswith("-")])
            return
        if prog in ("popd", "pop-location"):
            self.cwd_known = False
            return
        targets = ps_write_targets(prog, w[1:])
        for t, destructive in targets:
            self.check_target(t, prog, destructive)
            if prog in _PS_REMOVE and (any(re.match(r"-r(e|$)", a.lower()) for a in w[1:]) or os.path.isdir(os.path.join(self.cwd, _expand(t)))):
                self.check_lost(t, prog)
        if _PS_WRITES.get(prog, ("", False))[1] and (op == "(" or not targets):  # Remove-Item (expr); ... | Remove-Item
            self.record(_destructive(self.cfg, prog, "its target comes from an expression or a pipeline, which the guard cannot resolve"))
        colon = [x.split(":", 1)[1] for x in w if x.startswith("-") and ":" in x]  # -Path:file
        self.check_reads(w + colon + [t.replace("\\", "/") for _, t in redirs])

    def check_redirects(self, redirs: list[tuple[str, str]], ps: bool = False) -> None:
        for op, target in redirs:
            if ps:
                if target.lower() in ("$null", "nul"):
                    continue
                target = target.replace("\\", "/")
            self.check_target(target, f"redirect {op}", destructive=not op.endswith(">>"))

    def check_segment(self, depth: int, words: list[str], op: str = "", redirs: Optional[list[tuple[str, str]]] = None,
                      ps: bool = False) -> None:
        """Judge one command; op is the operator that ends it (| |& && ; ...), "" for the last one; ps: it is PowerShell."""
        w = words
        i = 0 if ps else program_at(w)
        if redirs:
            self.check_redirects(redirs, ps)
        if i >= len(w):
            return
        if ps:
            self.check_fs_ps(w, redirs or [], op)
        else:
            self.check_fs(w, i, redirs or [], op)
        prog = _base(w[i]) if ps else w[i].rsplit("/", 1)[-1]
        inner = windows_shell_command(w[i:])
        if inner:
            self.scan(inner, depth + 1, ps=True)
            return
        if prog in _SHELLS:
            for j in range(i + 1, len(w)):
                if (w[j] == "-c" or _SHELL_C_FLAG.fullmatch(w[j])) and j + 1 < len(w):
                    self.scan(w[j + 1], depth + 1)
            self.check_forged_hook(w[i:])
            return
        if prog in _INTERPRETERS or prog.startswith("python"):
            self.check_forged_hook(w[i:])
            for j in range(i + 1, len(w) - 1):
                if w[j] in ("-c", "-e", "-r", "--eval"):
                    self.check_code(w[j + 1])
        if prog == "eval":
            self.scan(" ".join(w[i + 1:]), depth + 1)
            return
        if prog in ("gh", "gh.exe") and w[i + 1:i + 3] == ["pr", "merge"]:
            self.record(Decision("ask", "'gh pr merge' merges a pull request on the server. Approve only if the user asked for it.", "merge:pr"))
            return
        if prog not in ("git", "git.exe"):
            return
        at = i
        i += 1
        git_dir = ""
        hooks_override = next((x for x in w[:at] if _HOOKS_OFF_ENV.match(x)), "") or self.hooks_env
        while i < len(w):
            if w[i] == "-C":
                git_dir = w[i + 1] if i + 1 < len(w) else ""
                i += 2
            elif w[i].lower().startswith("--config-env=core.hookspath"):
                hooks_override = w[i]
                i += 1
            elif w[i] in _GIT_SKIP2:
                if w[i] == "-c" and i + 1 < len(w) and w[i + 1].lower().split("=", 1)[0] == "core.hookspath":
                    hooks_override = w[i + 1]
                i += 2
            elif w[i].startswith("-"):
                i += 1
            else:
                break
        if i >= len(w):
            return
        sub, args = w[i], w[i + 1:]
        if sub not in _GIT_COMMANDS and depth <= MAX_DEPTH:
            alias = git(["config", "--get", f"alias.{sub}"], self.cwd if self.cwd_known and os.path.isdir(self.cwd) else None)[1].strip()
            if alias:  # `git ci` is judged as what it stands for
                rest = " ".join(shlex.quote(x) for x in args)
                self.scan(f"{alias[1:]} {rest}" if alias.startswith("!") else " ".join(shlex.quote(x) for x in w[at:i]) + f" {alias} {rest}", depth + 1)
                return
        b = self.repo_branch() if not git_dir else current_branch(resolve_path(git_dir, self.cwd) if self.cwd_known else git_dir)
        if hooks_override:
            self.record(_block(f"BLOCK: '{hooks_override}' switches the git hooks off or redirects them. Do not bypass the hooks."))
        if self.shared and not git_dir and sub in _SHARED_TREE and not (sub == "stash" and args[:1] in (["list"], ["show"])):
            self.record(_block(f"BLOCK: other agents are working in this work tree right now; 'git {sub}' would change files or the index "
                               "under them. Your own files you may commit: git commit -m \"<subject>\" -- <files>"))
        if self.shared and not git_dir and sub in ("commit", "add") and sweeps(sub, args):
            self.record(_block(f"BLOCK: other agents are working in this work tree right now; this 'git {sub}' would take their half-done "
                               "files too. Name yours: git add <new files> && git commit -m \"<subject>\" -- <files>"))
        if sub in ("switch", "checkout"):
            if not git_dir:
                self.track_switch(sub, args)
        elif sub == "merge":
            if b and self.cfg.is_protected(b):
                self.rule_merge(b, args)
        if sub in ("commit", "push") and self.unjudged:
            self.record(_block(f"BLOCK: this runs 'git {sub}' whatever the verdict of verify is. Join them: "
                               + (f"vf; if ($?) {{ git {sub} … }}" if ps else f"vf && git {sub} …")))
        if sub == "commit":
            if b and self.cfg.is_protected(b):
                self.rule_commit(b)
        elif sub == "push":
            self.rule_push(b, args)
        # 1b rules run last: where an older rule already asks, its message is the one shown
        self.record(guard_hooks_bypass(sub, args))
        where = os.path.join(self.cwd, git_dir) if self.cwd and git_dir else (git_dir or self.cwd or None)
        self.record(guard_moves(self.cfg, b, sub, args, where))
        self.record(guard_destructive(self.cfg, sub, args, where))
        if sub == "push":
            self.record(guard_force_push(self.cfg, b, args))


# ---------------------------------------------------------------- rules (messages are verbatim from guard-git.sh)
def _block(msg: str) -> Decision:
    return Decision("block", msg)


def protected_policy(cfg: Config) -> str:
    """git.protected_commit: "allow" | "block" | anything else means "ask"."""
    v = cfg.cfg("git.protected_commit", "ask")
    return v if v in ("allow", "block") else "ask"


def merge_hint(cfg: Config, branch: str) -> str:
    conv = cfg.cfg("guards.merge_convention", "")
    text = (f"Convention: {conv}" if conv else "") + f"\nInspect the convention first: git log --first-parent --merges -5 {branch} --oneline"
    return "\n".join(line for line in text.split("\n") if line)


def guard_merge(cfg: Config, b: str, args: list[str]) -> Decision:
    """`git merge` on protected branch b: needs --no-ff; --ff-only and --squash are always blocked."""
    if any(a in ("--abort", "--continue", "--quit") for a in args):
        return ALLOW
    why = ""
    for a in args:
        if a == "--squash":
            why = "--squash is not allowed"
        elif a == "--ff-only" and not why:
            why = "--ff-only is not allowed"
    if not why:
        if "--no-ff" in args:
            return guard_onto(cfg, b, "git merge", "merge")
        why = "a plain 'git merge' can fast-forward"
    return _block(f"BLOCK: {why} on protected branch '{b}'. Use: git merge --no-ff <branch>\n{merge_hint(cfg, b)}")


def guard_onto(cfg: Config, b: str, what: str, grant: str = "commit") -> Decision:
    """`what` adds to protected branch b or moves it without being called `git commit`; follows git.protected_commit too."""
    policy = protected_policy(cfg)
    if policy == "allow":
        return ALLOW
    if policy == "block":
        return _block(f"BLOCK: '{what}' changes protected branch '{b}' (git.protected_commit=block). Work on a task branch.")
    return Decision("ask", f"'{what}' changes protected branch '{b}'. Approve only if the user asked for it.", f"{grant}:{b}")


_IN_PROGRESS = frozenset(("--abort", "--continue", "--quit", "--skip"))


def guard_moves(cfg: Config, b: str, sub: str, args: list[str], cwd: Optional[str] = None) -> Decision:
    """The other ways to change a protected branch: on it (b) cherry-pick, revert, am, rebase, pull of another branch, reset to
    another commit; from any branch moving or deleting its ref (branch -f, switch -C, update-ref, fetch src:dst, ...)."""
    flags, operands, after = parse_opts(args)
    fl = set(flags)
    on = bool(b) and cfg.is_protected(b)

    def there(name: str) -> bool:
        """name is a protected branch that exists: `git branch -M main` in a new repository moves nothing."""
        return cfg.is_protected(name) and git(["rev-parse", "--verify", "-q", f"refs/heads/{name}"], cwd)[0] == 0

    if on and sub in ("cherry-pick", "revert", "am", "rebase") and not fl & _IN_PROGRESS:
        if sub != "am" or not fl & {"--show-current-patch"}:
            return guard_onto(cfg, b, f"git {sub}")
    if on and sub == "pull" and len(operands) > 1 and any(s.lstrip("+").split(":")[0] not in (b, f"refs/heads/{b}") for s in operands[1:]):
        return guard_onto(cfg, b, "git pull <other branch>", "merge")
    if on and sub == "reset" and after is None and len(operands) == 1 and operands[0] not in ("HEAD", "@") and not fl & {"--hard", "--merge", "--keep"}:
        if git(["rev-parse", "--verify", "-q", f"{operands[0]}^{{commit}}"], cwd)[0] == 0:
            return guard_onto(cfg, b, "git reset <commit>")
    moved = ""
    if sub == "branch":
        force = fl & {"-f", "--force", "-M", "-C"}
        if fl & {"-d", "--delete", "-D"} and not fl & {"-r", "--remotes"}:
            moved = next((n for n in operands if there(n)), "")
        elif fl & {"-m", "--move", "-M"}:  # renaming takes the old name away and, forced, replaces the new one
            operands = [a for a in args if not a.startswith("-")]  # the -m of `git branch` takes no value, unlike the one of commit
            old, new = operands[0] if len(operands) > 1 else b, operands[-1] if operands else ""
            if old != new:
                moved = old if old and there(old) else new if force and there(new) else ""
        elif force and operands:
            target = operands[-1] if fl & {"-C", "-c", "--copy"} else operands[0]
            moved = target if there(target) else ""
    elif sub in ("switch", "checkout", "worktree"):
        for k, a in enumerate(args[:-1]):
            if a in ("-C", "-B", "--force-create") and there(args[k + 1]):
                moved = args[k + 1]
        for a in args:
            m = re.match(r"(?:-[CB]|--force-create=)(.+)", a)
            if m and there(m[1]):
                moved = m[1]
    elif sub == "update-ref":
        name = operands[0] if operands else ""
        if name.startswith("refs/heads/") and there(name[11:]):
            moved = name[11:]
        elif name == "HEAD" and on:
            moved = b
    elif sub == "fetch":
        for spec in operands[1:]:
            src, colon, dst = spec.lstrip("+").partition(":")
            src, dst = (x[11:] if x.startswith("refs/heads/") else x for x in (src, dst))
            # `git fetch origin main:main` only brings a local main up to date with its remote
            if colon and there(dst) and (operands[0] == "." or src != dst or spec.startswith("+") or fl & {"-f", "--force"}):
                moved = dst
    return guard_onto(cfg, moved, f"git {sub}") if moved else ALLOW


def guard_commit(cfg: Config, b: str) -> Decision:
    policy = protected_policy(cfg)
    if policy == "allow":
        return ALLOW
    if policy == "block":
        return _block(f"BLOCK: commit on protected branch '{b}' (git.protected_commit=block). Create a task branch: git switch -c <type>/<name>")
    return Decision("ask", f"Commit on protected branch '{b}'. Approve only if the user asked for it; otherwise create a task branch first.", f"commit:{b}")


def _push_parse(args: list[str]) -> tuple[bool, list[str]]:
    """(--all/--mirror given, refspecs) of `git push` arguments; the first operand is the remote."""
    remote = ""
    push_all = False
    skip = False
    specs: list[str] = []
    for a in args:
        if skip:
            skip = False
        elif a in ("-o", "--push-option", "--repo", "--receive-pack", "--exec"):
            skip = True
        elif a in ("--all", "--mirror"):
            push_all = True
        elif a.startswith("-"):
            pass
        elif not remote:
            remote = a
        else:
            specs.append(a)
    return push_all, specs


def _push_hit(cfg: Config, b: str, args: list[str]) -> str:
    """The protected branch a `git push` targets ("" when none); b is the branch the push is judged on."""
    push_all, specs = _push_parse(args)
    hit = "every branch (--all/--mirror)" if push_all else ""
    if not specs:
        if b and cfg.is_protected(b):
            hit = b
    else:
        for s in specs:
            if s.startswith("+"):
                s = s[1:]
            dst = s.rsplit(":", 1)[-1]
            if dst == "HEAD":
                dst = b
            if dst.startswith("refs/heads/"):
                dst = dst[len("refs/heads/"):]
            if dst and cfg.is_protected(dst):
                hit = dst
    return hit


def guard_push(cfg: Config, b: str, args: list[str]) -> Decision:
    """`git push` that targets a protected branch (b is the branch the push is judged on)."""
    hit = _push_hit(cfg, b, args)
    if not hit:
        return ALLOW
    policy = protected_policy(cfg)
    if policy == "allow":
        return ALLOW
    if policy == "block":
        return _block(f"BLOCK: push to protected branch '{hit}' (git.protected_commit=block). Push a task branch and merge with --no-ff.")
    return Decision("ask", f"Push to protected branch '{hit}'. Approve only if the user asked for it; prefer pushing a task branch.",
                    "" if " " in hit else f"push:{hit}")


# ---------------------------------------------------------------- 1b rules: hooks, destructive git, force push, verify pipe
_VALUE_NEXT = frozenset("mFcCto")  # short options whose value is the next argument unless it is attached (-m msg, -mmsg)
_VALUE_STOP = frozenset("Su")  # short options with an optional attached value: the rest of the bundle belongs to it
_LONG_VALUE = frozenset(("--message", "--file", "--author", "--date", "--template", "--reuse-message", "--reedit-message",
                         "--fixup", "--squash", "--cleanup", "--push-option", "--repo", "--receive-pack", "--exec"))
_CONFIG_READ = frozenset(("--get", "--get-all", "--get-regexp", "--list", "-l", "--get-urlmatch", "--unset", "--unset-all"))


_ABBREVIATED = {"--no-verify": "--no-veri", "--hard": "--ha", "--mirror": "--mi", "--delete": "--de"}  # git accepts any unique prefix


def parse_opts(args: list[str]) -> tuple[list[str], list[str], Optional[list[str]]]:
    """(flags, operands, words after "--" or None) of git arguments.

    Short bundles are split (-nm -> -n -m) and the value of an option that takes one is skipped, so
    `commit -m -n` has no -n flag. Long flags keep their "=value".
    """
    flags: list[str] = []
    operands: list[str] = []
    after: Optional[list[str]] = None
    k = 0
    while k < len(args):
        a = args[k]
        k += 1
        if a == "--":
            after = list(args[k:])
            break
        if a.startswith("--"):
            flags.append(next((full for full, short in _ABBREVIATED.items() if a.startswith(short) and full.startswith(a)), a))
            if "=" not in a and a in _LONG_VALUE and k < len(args):
                k += 1
        elif a.startswith("-") and len(a) > 1:
            j = 1
            while j < len(a):
                ch = a[j]
                flags.append("-" + ch)
                j += 1
                if ch in _VALUE_STOP:
                    break
                if ch in _VALUE_NEXT:
                    if j >= len(a) and k < len(args):
                        k += 1
                    break
        else:
            operands.append(a)
    return flags, operands, after


def sweeps(sub: str, args: list[str]) -> bool:
    """git add / git commit that takes more than the files it names."""
    flags, operands, after = parse_opts(args)
    names = [*operands, *(after or [])]
    everything = not names or any(n in (".", "*", ":/", "./") for n in names)
    if sub == "add":
        return everything and not set(flags) & {"-n", "--dry-run"}
    return everything or bool(set(flags) & {"-a", "--all", "--amend"})


def guard_hooks_bypass(sub: str, args: list[str]) -> Decision:
    """--no-verify (commit -n too) and core.hooksPath changes turn the git hooks off."""
    flags, operands, _ = parse_opts(args)
    if "--no-verify" in flags or (sub == "commit" and "-n" in flags):
        return _block(f"BLOCK: 'git {sub}' skips the git hooks (--no-verify / -n). Fix what the hook reports instead of bypassing it.")
    if sub == "config" and not set(flags) & _CONFIG_READ:
        at = next((k for k, a in enumerate(operands) if a.lower().split("=", 1)[0] == "core.hookspath"), -1)
        # `git config <key>` and `git config get <key>` print the value; a word after the key is a new value
        if at >= 0 and operands[0] != "unset" and (at + 1 < len(operands) or "=" in operands[at] or operands[0] == "set"):
            return _block("BLOCK: 'git config core.hooksPath' redirects the git hooks. Do not bypass the hooks.")
    return ALLOW


def destructive_policy(cfg: Config) -> str:
    """guards.destructive: "allow" | "block" | anything else means "ask"."""
    v = cfg.cfg("guards.destructive", "ask")
    return v if v in ("allow", "block") else "ask"


def _destructive(cfg: Config, what: str, why: str, grant: str = "") -> Decision:
    policy = destructive_policy(cfg)
    if policy == "allow":
        return ALLOW
    if policy == "block":
        return _block(f"BLOCK: destructive command '{what}' ({why}) (guards.destructive=block).")
    return Decision("ask", f"Destructive command '{what}': {why}. Approve only if the user asked for it.", grant)


_GONE_RE = re.compile(r"^[*+ ]\s+(\S+)\s+\S+\s+\[[^\]]*: gone\]")


def branches_gone(names: list[str], cwd: Optional[str] = None) -> bool:
    """True when every name is a local branch whose upstream is gone, per `git branch -vv` (`[origin/x: gone]`).

    That is what /clean_gone deletes: the remote branch was merged and removed. False for no names, an unknown
    branch, or when git fails, so every doubt keeps the question.
    """
    rc, out = git(["-c", "color.branch=never", "branch", "-vv"], cwd)
    if rc != 0:
        return False
    gone = {m.group(1) for m in map(_GONE_RE.match, out.splitlines()) if m}
    return bool(names) and all(n in gone for n in names)


def guard_destructive(cfg: Config, sub: str, args: list[str], cwd: Optional[str] = None) -> Decision:
    """Git commands that throw work away. Which ones: see the table in docs/reference.md (Guards).

    `git branch -D` of local branches whose upstream is gone is allowed (never a protected one, never under
    guards.destructive=block); `cwd` is where `git branch -vv` is asked.
    """
    flags, operands, after = parse_opts(args)
    fl = set(flags)
    why = ""

    def modified(paths: list[str], at: Optional[str] = cwd) -> bool:
        """Tracked files among paths ([] = all) have changes that are not committed."""
        rc, out = git(["status", "--porcelain", "--untracked-files=no", "--", *paths], at)
        return rc == 0 and bool(out.strip())

    if sub == "reset" and fl & {"--hard", "--merge", "--keep"}:
        why = "discards changes in the working tree"
    elif sub == "branch" and ("-D" in fl or (fl & {"-d", "--delete"} and fl & {"-f", "--force"})):
        if (destructive_policy(cfg) != "block" and not fl & {"-r", "--remotes"}
                and not any(cfg.is_protected(n) for n in operands) and branches_gone(operands, cwd)):
            return ALLOW
        why = "deletes a branch even if it is not merged"
    elif sub == "clean" and fl & {"-f", "--force"} and not fl & {"-n", "--dry-run"}:
        why = "deletes untracked files"
    elif sub == "stash" and operands[:1] in (["drop"], ["clear"]):
        why = "drops stashed work"
    elif sub == "checkout" and (after or "." in operands):
        why = "overwrites files in the working tree"
    elif sub == "checkout" and not fl & {"-b", "-B", "--orphan", "-t", "--track", "-d", "--detach"} and (
            modified(operands[1:]) if len(operands) > 1 else
            bool(operands) and not fl & {"-f", "--force"} and git(["rev-parse", "--verify", "-q", operands[0]], cwd)[0] != 0 and modified(operands)):
        why = "overwrites files in the working tree"
    elif sub in ("checkout", "switch") and fl & {"-f", "--force", "--discard-changes"} and modified([]):
        why = "discards changes in the working tree"
    elif sub == "rm" and fl & {"-f", "--force"} and "--cached" not in fl and operands and modified(operands):
        why = "deletes files with changes that are not committed"
    elif sub == "worktree" and operands[:1] == ["remove"] and len(operands) > 1:
        lost = worktree_losses(resolve_path(operands[1], os.path.abspath(cwd or ".")))
        if lost:
            why = f"deletes files that only this work tree has: {', '.join(lost[:4])}"
    elif sub == "restore" and (not fl & {"--staged", "-S"} or fl & {"--worktree", "-W"}):
        why = "overwrites files in the working tree"
    elif sub == "push" and (fl & {"--delete", "-d"} or any(s.startswith(":") for s in _push_parse(args)[1])):
        why = "deletes a remote branch or tag"
    elif sub in ("filter-branch", "filter-repo"):
        why = "rewrites history"
    elif sub == "update-ref" and "-d" in fl:
        why = "deletes a ref"
    elif sub == "reflog" and operands[:1] == ["expire"]:
        why = "drops reflog entries"
    elif sub == "gc" and "--prune=now" in fl:
        why = "deletes unreachable objects at once"
    return _destructive(cfg, f"git {sub}", why, f"git:{sub}") if why else ALLOW


def guard_force_push(cfg: Config, b: str, args: list[str]) -> Decision:
    """A force push to a protected branch is always blocked; to any other branch it follows guards.destructive."""
    flags, _, _ = parse_opts(args)
    forced = any(f in ("-f", "--force", "--force-if-includes") or f.startswith("--force-with-lease") for f in flags)
    forced = forced or any(s.startswith("+") for s in _push_parse(args)[1])
    if not forced:
        return ALLOW
    hit = _push_hit(cfg, b, args)
    if hit:
        return _block(f"BLOCK: force push to protected branch '{hit}'. Push a task branch and merge with --no-ff.")
    return _destructive(cfg, "git push --force", "rewrites the history of a remote branch", "git:push-force")


_VERIFY_NAMES = frozenset(("verify.py", "verify.sh", "vf"))


def _base(word: str) -> str:
    name = word.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name[:-4] if name.endswith(".exe") else name


def is_verify_command(words: list[str]) -> bool:
    """words (starting at the program) run verify: vf, verify.py, verify.sh, or an interpreter running one of them."""
    if not words:
        return False
    prog = _base(words[0])
    if prog in _VERIFY_NAMES:
        return True
    if prog in _SHELLS or prog == "py" or prog.startswith("python"):
        for a in words[1:]:
            if not a.startswith("-"):
                return _base(a) in _VERIFY_NAMES
    return False


def runs_checks(words: list[str], w: list[str]) -> bool:
    """The segment `words` (w: from its program on) runs the checks, and is not itself the condition that looks at the result."""
    return is_verify_command(w) and words[0] not in ("if", "elif", "while", "until", "!") and not {"--detect", "--help", "-h", "--edit", "--print-migrated-config"} & set(w)


def statements(cmd: str, ps: bool = False) -> list[tuple[list[str], str, bool]]:
    """Commands of cmd as (words, operator after it, a group opens in front of it). Unlike seg_ops, the operator after `( ... )`
    is the one that follows the bracket (`(vf) || true`), and shell comments are left out."""
    out: list[tuple[list[str], str, bool]] = []
    words: list[str] = []
    opened = target = comment = False
    for kind, text in [*(lex_ps(cmd) if ps else lex(cmd)), ("op", "")]:
        if comment and text not in ("\n", ""):
            continue
        comment = False
        if kind == "word":
            comment = not ps and not target and text.startswith("#")
            if not (target or comment):
                words.append(text)
            target = False
        elif kind in ("redir", "redir_in"):
            target = True
        elif kind == "op":
            target = False
            if words:
                out.append((words, text, opened))
                words, opened = [], False
            elif text in ("(", "{"):
                opened = True
            elif text and out and out[-1][1] in (")", "}") and not opened:
                out[-1] = (out[-1][0], text, out[-1][2])
    return out


_CLOSERS = frozenset(("}", "fi", "done", "esac"))
_CONTROL = frozenset(("if", "then", "else", "elif", "for", "while", "until", "do", "case", "select", "function"))
_PRINTS = frozenset(("echo", "printf", "write-host", "write-output"))


def loses_verdict(stmts: list[tuple[list[str], str, bool]], ps: bool, errexit: bool, pipefail: bool) -> bool:
    """`vf || true`, `vf; echo done`: follow the line as if the checks had failed. True when all that still runs is commands that
    succeed and say nothing about the failure, so that the line ends in exit 0. Anything else that runs, or a construct that is
    not followed (if, loops, `&`), is no: `vf; git status` and `vf || echo FAIL` are ordinary."""
    def program(words: list[str]) -> list[str]:
        return ps_command(words) if ps else strip_prefix(words)

    def pipeline_end(k: int) -> int:
        while stmts[k][1] in ("|", "|&") and k + 1 < len(stmts):
            k += 1
        return k

    def hides(start: int) -> bool:
        k = pipeline_end(start)
        op = stmts[k][1]
        if op in (";", "\n") and errexit and (k == start or pipefail):
            return False
        failed = True
        while k + 1 < len(stmts):
            k += 1
            words, after, opened = stmts[k]
            if op not in (";", "\n", "&&", "||") or words[0].lower() in _CONTROL:
                return False
            if words[0] in _CLOSERS:
                op = after
                continue
            if op == ("&&" if failed else "||"):  # does not run
                if opened or words[0] == "{":
                    return False
                k = pipeline_end(k)
                op = stmts[k][1]
                continue
            w = program(words) or words
            prog = _base(w[0])
            if after in ("|", "|&", "&"):
                return False
            if prog in _PRINTS:
                text = re.sub(r"\$\(date[^()]*\)", "", " ".join(w[1:]))
                if op == "||" or re.search(r"\$[\w?{(]|`", text):  # reports the failure, or shows a value
                    return False
            elif words[:2] in (["exit", "0"], ["return", "0"]) or w[:2] in (["exit", "0"], ["return", "0"]):
                return True
            elif prog not in ("true", ":", "$true"):
                return False
            failed, op = False, after
        return not failed

    for k, (words, _, _) in enumerate(stmts):
        if words[0] == "set":
            errexit = errexit or any(re.fullmatch(r"-[a-z]*e[a-z]*", x) for x in words[1:])
            pipefail = pipefail or "pipefail" in words
        elif runs_checks(words, program(words)) and hides(k):
            return True
    return False


def keeps_verdict(rest: list[tuple[list[str], list[tuple[str, str]], str]]) -> bool:
    """rest: the segments after `vf |`. True when the end of the pipeline still shows the VERDICT line (tail, tee, cat keep
    the last line; head and grep may drop it) and nothing runs on the lost exit code (`vf | tail && git commit`)."""
    for words, _, op in rest:
        w = strip_prefix(words)
        last = bool(w) and _base(w[0]) in ("select", "select-object") and "-last" in [x.lower() for x in w]  # PowerShell's tail
        if not last and (not w or _base(w[0]) not in ("tail", "tee", "cat") or "-f" in w):
            return False
        if op not in ("|", "|&"):
            return op not in ("&&", "||")
    return False


def guard_verify_pipe() -> Decision:
    return _block("BLOCK: piping verify into another command hides its exit code (a FAIL looks like success). "
                  "Run it bare (its output is short), or end the line with `| tail -N`, which keeps the VERDICT line; "
                  "nothing may follow that with && or ||.")


def guard_lost_verdict() -> Decision:
    return _block("BLOCK: this line ends in success even when verify fails (`vf || true`, `vf; echo done`). "
                  "Run verify as the last command; to go on after a FAIL, show its exit code: `vf; echo \"exit $?\"`.")


def finalize(d: Decision) -> Decision:
    """AGENTKIT_HEADLESS=1: nobody can answer a question, so every ask becomes a block."""
    if d.kind == "ask" and os.environ.get("AGENTKIT_HEADLESS") == "1":
        return Decision("block", "BLOCK (AGENTKIT_HEADLESS=1: no user to ask): " + d.message)
    return d


# ---------------------------------------------------------------- variables
_VAR = re.compile(r"\$(?:\{(\w+)\}|([A-Za-z_]\w*))")
_ASSIGN = re.compile(r"([A-Za-z_]\w*)=(.*)", re.S)
_MKTEMP = re.compile(r"\$\(mktemp(?: -d)?\)")  # with no template of its own it writes to the scratch directory
_CYGPATH = re.compile(r"\$\(cygpath(?: -[a-z])? (['\"]?)([^'\"]+)\1\)")
_PWD = re.compile(r"\$\(pwd\)")
_KNOWN_ENV = frozenset(("TEMP", "TMP", "TMPDIR", "USERPROFILE", "CLAUDE_PROJECT_DIR"))  # the same in the hook and in the command's shell
_MAX_COMBINATIONS = 64  # loops over more values than this stay unresolved
_INTERPRETERS = frozenset(("py", "node", "perl", "ruby", "php", "deno", "bun"))
# variables that git, husky and pre-commit read: they do what --no-verify does
_HOOKS_OFF_ENV = re.compile(r"(?i)(GIT_CONFIG_KEY_\d+=core\.hookspath|GIT_CONFIG_PARAMETERS=.*core\.hookspath|HUSKY=0|SKIP=\S)")
# not aliases, so not worth asking git about (git itself lets no alias replace one of its commands)
_GIT_COMMANDS = frozenset("""add am annotate apply archive bisect blame branch bundle cat-file check-ignore checkout cherry cherry-pick clean clone commit
    commit-tree config count-objects describe diff diff-tree fetch for-each-ref format-patch fsck gc grep hash-object help init lfs log ls-files
    ls-remote ls-tree maintenance merge merge-base mv notes prune pull push range-diff read-tree rebase reflog remote repack replace reset restore
    rev-list rev-parse revert rm shortlog show show-ref sparse-checkout stash status submodule switch symbolic-ref tag update-index update-ref
    verify-commit version whatchanged worktree write-tree""".split())
_SHARED_TREE = frozenset(("stash", "switch", "checkout", "restore", "reset", "clean", "merge", "rebase", "pull", "cherry-pick", "revert", "am"))


def program_at(words: list[str]) -> int:
    """Index of the program a segment really runs: after env assignments, block openers (do, then) and wrappers with
    their options (`sudo -u x`, `timeout -k 5 10`, `xargs -n 1`). len(words) when it runs none (`command -v git`)."""
    i = 0
    while i < len(words):
        name = _base(words[i])
        if name in _WRAPPERS:
            valued, own = _WRAPPERS[name]
            i += 1
            while i < len(words) and words[i].startswith("-") and len(words[i]) > 1:
                opt = words[i]
                if name == "command" and opt in ("-v", "-V"):
                    return len(words)
                i += 2 if len(opt) == 2 and opt[1] in valued else 1
            i += own
        elif _ENV_ASSIGN.match(words[i]) or words[i] in _SKIP_WORDS:
            i += 1
        else:
            break
    return min(i, len(words))


def strip_prefix(words: list[str]) -> list[str]:
    """words from the program on, see program_at."""
    return words[program_at(words):]


def expand_vars(text: str, values: dict[str, str]) -> str:
    return _VAR.sub(lambda m: values.get(m[1] or m[2], m[0]), text)


def expand_words(words: list[str], values: dict[str, str]) -> list[str]:
    """words with the variables replaced. A value with blanks may be split by the shell: its parts are added as words of their own."""
    out = []
    for w in words:
        new = expand_vars(w, values)
        out.append(new)
        if new != w and any(re.search(r"\s", values.get(m[1] or m[2], "")) for m in _VAR.finditer(w)):
            out += new.split()
    return out


_DESTRUCTIVE_PROGS = frozenset(("rm", "rmdir", "shred", "unlink", "mv", "truncate", "dd"))
_DEVICE_OK = frozenset(("/dev/null", "/dev/stdout", "/dev/stderr"))
_SECRET_HINT = re.compile(r"\.env|\.pem|id_rsa", re.I)
_DRIVE = re.compile(r"^[A-Za-z]:")


def _has_variable(t: str) -> bool:
    """t holds a shell variable or command substitution the guard cannot expand (a leading $HOME is fine)."""
    for pre in ("${HOME}", "$HOME"):
        if t.startswith(pre) and (len(t) == len(pre) or t[len(pre)] in "/\\"):
            t = t[len(pre):]
            break
    return "$" in t or "`" in t


def _anchored(t: str) -> bool:
    """t does not depend on the current directory."""
    return t.startswith(("/", "~", "$HOME", "${HOME}")) or bool(_DRIVE.match(t))


def _pathlike(c: str) -> bool:
    return "/" in c or "\\" in c or "." in c or c.startswith("~") or bool(_SECRET_HINT.search(c))


def _operands(args: list[str], value_flags: frozenset = frozenset()) -> list[str]:
    """Non-option arguments. Options in value_flags take the next argument (also at the end of a short bundle: -ne script)."""
    ops: list[str] = []
    k = 0
    dd = False
    while k < len(args):
        a = args[k]
        k += 1
        if dd:
            ops.append(a)
        elif a == "--":
            dd = True
        elif a.startswith("-") and len(a) > 1:
            if a in value_flags or (not a.startswith("--") and len(a) > 2 and "-" + a[-1] in value_flags):
                k += 1
        else:
            ops.append(a)
    return ops


def _target_dir(args: list[str]) -> str:
    """The directory given with -t / --target-directory (cp, mv, ln, install), "" if none."""
    for k, a in enumerate(args):
        if a in ("-t", "--target-directory"):
            return args[k + 1] if k + 1 < len(args) else ""
        if a.startswith("--target-directory="):
            return a.split("=", 1)[1]
        if a.startswith("-t") and not a.startswith("--") and len(a) > 2:
            return a[2:]
        if a.startswith("-") and not a.startswith("--") and a.endswith("t") and len(a) > 2:  # -rt DIR
            return args[k + 1] if k + 1 < len(args) else ""
    return ""


def _inplace(args: list[str], stop: str, long_name: str = "--in-place") -> bool:
    """sed/perl in-place switch: -i, -i.bak, -ni ...; a short bundle ends at a switch that takes the rest as its value."""
    for a in args:
        if a == long_name or a.startswith(long_name + "="):
            return True
        if a.startswith("-") and not a.startswith("--"):
            for ch in a[1:]:
                if ch == "i":
                    return True
                if ch in stop:
                    break
    return False


_CP_VALUE = frozenset(("-t", "--target-directory", "-S", "--suffix", "-m", "--mode", "-o", "--owner", "-g", "--group"))


def write_targets(prog: str, args: list[str]) -> list[tuple[str, bool]]:
    """(path, destructive) for each path that program `prog` writes or deletes. destructive: an unresolved path is asked about."""
    if prog in ("rm", "rmdir", "shred", "unlink"):
        return [(t, True) for t in _operands(args)]
    if prog == "touch":
        return [(t, False) for t in _operands(args, frozenset(("-d", "-t", "-r", "--date", "--reference")))]
    if prog == "mkdir":
        return [(t, False) for t in _operands(args, frozenset(("-m", "--mode")))]
    if prog in ("chmod", "chown", "chgrp"):
        ops = _operands([a.replace("-", "=", 1) if prog == "chmod" and re.match(r"-[rwxXst]+(,|$)", a) else a for a in args])  # -x is a mode
        return [(t, False) for t in (ops if any(a.startswith("--reference") for a in args) else ops[1:])]
    if prog == "truncate":
        return [(t, True) for t in _operands(args, frozenset(("-s", "-r", "--size", "--reference")))]
    if prog == "tee":
        return [(t, False) for t in _operands(args)]
    if prog == "mv":
        out = [(t, True) for t in _operands(args, _CP_VALUE)]
        d = _target_dir(args)
        return out + ([(d, True)] if d else [])
    if prog in ("cp", "ln", "install"):
        d = _target_dir(args)
        ops = _operands(args, _CP_VALUE)
        if d:
            return [(d, False)]
        return [(ops[-1], False)] if len(ops) >= 2 else []
    if prog in ("curl", "wget"):
        short, long = ("o", ("--output", "--output-dir")) if prog == "curl" else ("OP", ("--output-document", "--directory-prefix"))
        out = [(b, False) for a, b in zip(args, args[1:]) if a in long or re.fullmatch(rf"-[A-Za-z]*[{short}]", a)]
        return [x for x in out if x[0] != "-"] + [(a.split("=", 1)[1], False) for a in args if a.startswith(tuple(f"{x}=" for x in long))]
    if prog == "rsync":
        ops = _operands(args, frozenset(("-e", "--rsh", "--exclude", "--include", "--filter", "-f")))
        return [(ops[-1], False)] if len(ops) >= 2 and not re.match(r"[^/]{2,}:", ops[-1]) else []
    if prog in ("tar", "unzip"):
        flag = ("-C", "--directory") if prog == "tar" else ("-d",)
        return [(b, False) for a, b in zip(args, args[1:]) if a in flag] if prog == "unzip" or any(re.match(r"-?[a-z]*x", a) for a in args[:1]) else []
    if prog == "dd":
        return [(a[3:], True) for a in args if a.startswith("of=")]
    if prog == "sed" and _inplace(args, "efl"):
        ops = _operands(args, frozenset(("-e", "-f", "-l", "--expression", "--file", "--line-length")))
        scripted = any(a in ("-e", "-f", "--expression", "--file") or a.startswith(("--expression=", "--file=")) or
                       (a.startswith("-") and not a.startswith("--") and a[-1] in "ef") for a in args)
        return [(t, True) for t in (ops if scripted else ops[1:])]
    if prog == "perl" and _inplace(args, "eEMmIdDVCxF0123456789"):
        ops = _operands(args, frozenset(("-e", "-E")))
        scripted = any(a in ("-e", "-E") or (a.startswith("-") and not a.startswith("--") and a[-1] in "eE") for a in args)
        return [(t, True) for t in (ops if scripted else ops[1:])]
    return []


# ---------------------------------------------------------------- PowerShell
_PS_CD = frozenset(("cd", "chdir", "sl", "set-location", "pushd", "push-location"))
_PS_KEYWORDS = frozenset(("return", "throw", "try", "else", "do", "finally", "begin", "process", "end", "."))
_PS_ASSIGN = re.compile(r"^(?:\[[\w.\[\]]+\])?\$[\w:.]+\s*[-+*/]?=(.*)$", re.S)
# cmdlet and aliases -> (which arguments are written, destructive); destructive: an unresolved path is asked about
_PS_WRITES: dict[str, tuple[str, bool]] = {
    **dict.fromkeys(("remove-item", "ri", "rm", "rmdir", "rd", "del", "erase", "clear-content", "clc",
                     "move-item", "mi", "mv", "move"), ("all", True)),
    **dict.fromkeys(("rename-item", "rni", "ren"), ("first", True)),
    **dict.fromkeys(("copy-item", "cpi", "cp", "copy"), ("dest", False)),
    **dict.fromkeys(("set-content", "sc", "add-content", "ac", "out-file", "tee-object", "tee", "new-item", "ni", "mkdir", "md",
                     "export-csv", "epcsv", "export-clixml"), ("first", False)),
}
_PS_REMOVE = frozenset(("remove-item", "ri", "rm", "rmdir", "rd", "del", "erase"))
_PS_PATH_PARAMS = ("path", "literalpath", "pspath", "filepath")
_PS_VALUE_PARAMS = ("value", "encoding", "itemtype", "type", "filter", "include", "exclude", "erroraction", "ea", "name", "newname",
                    "stream", "credential", "width", "delimiter", "inputobject", "variable", "target", "tosession", "fromsession")


def ps_command(words: list[str]) -> list[str]:
    """words without what may stand before a PowerShell command: `$x =`, `return`, `try`, `.` ..."""
    while words:
        m = _PS_ASSIGN.match(words[0])
        if m:
            words = ([m[1]] if m[1] else []) + words[1:]
        elif len(words) > 1 and words[0].startswith(("$", "[")) and words[1] in ("=", "+="):
            words = words[2:]
        elif words[0].lower() in _PS_KEYWORDS:
            words = words[1:]
        else:
            break
    return words


def ps_write_targets(prog: str, args: list[str]) -> list[tuple[str, bool]]:
    """write_targets for PowerShell: (path, destructive) for each path that `prog` writes or deletes."""
    if prog not in _PS_WRITES:
        return write_targets(prog, args)  # sed, touch, ... from Git for Windows
    which, destructive = _PS_WRITES[prog]
    pos: list[str] = []
    path = dest = ""
    k = 0
    while k < len(args):
        a = args[k]
        k += 1
        if not a.startswith("-") or len(a) == 1:
            pos.append(a)
            continue
        name, colon, val = a[1:].partition(":")
        name = name.lower()
        is_path = len(name) > 1 and any(p.startswith(name) for p in _PS_PATH_PARAMS) or name == "lp"
        is_dest = len(name) > 1 and "destination".startswith(name)
        if not (is_path or is_dest or name in _PS_VALUE_PARAMS):  # a switch, or unknown: the next word may be a path
            continue
        if not colon:
            val = args[k] if k < len(args) else ""
            k += 1
        if is_path:
            path = val
        elif is_dest:
            dest = val
    if which == "all":
        found = [path, dest, *pos]
    elif which == "dest":
        found = [dest or (pos[0:1] if path else pos[1:2] or [""])[0]] if dest or pos else []
    else:
        found = [path or (pos[0] if pos else "")]
    return [(t, destructive) for t in found if t]


def windows_shell_command(words: list[str]) -> str:
    """The command line inside `powershell -Command ...`, `pwsh -c ...`, `cmd /c ...` or `iex ...`, else ""."""
    prog, args = _base(words[0]), words[1:]
    if prog in ("iex", "invoke-expression"):
        return " ".join(a for a in args if a.lower() != "-command")
    for k, a in enumerate(args):
        if prog in ("powershell", "pwsh") and len(a) > 1 and "-command".startswith(a.lower()):
            return " ".join(args[k + 1:])
        if prog == "cmd" and a.lower() in ("/c", "/k", "//c", "//k"):
            return re.sub(r"(?<=\s)//?[A-Za-z](?=\s|$)", "", " ".join(args[k + 1:]))  # without cmd's own switches (/s /q)
    return ""


# ---------------------------------------------------------------- paths and the fs rules (1b)
IS_NT = os.name == "nt"
_MSYS_DRIVE = re.compile(r"^/([A-Za-z])(?=/|$)")
_HOME_VAR = re.compile(r"^\$(\{HOME\}|HOME)(?=[/\\]|$)")
_ABS_PATTERN = re.compile(r"^(/|[A-Za-z]:)")
_GLOB_CHARS = "*?["
FS_ALLOW_WRITE = ["/tmp/**", "~/.cache/**", "{tmp}/**"]  # {tmp} = the OS scratch directory
# Claude Code's own files for this work (plan mode, its memory): it asks about them itself where that is needed
FS_ASK_WRITE = [".agentkit.json", ".agentkit/scripts/**", ".claude/settings.json", ".claude/settings.local.json"]  # the guards' own files
FS_ALWAYS_WRITE = ["{claude}/plans/**", "{claude}/projects/*/memory/**"]  # {claude} = $CLAUDE_CONFIG_DIR or ~/.claude
FS_DENY_READ = ["~/.ssh/**", "~/.aws/**", "~/.config/gh/**", "~/.gnupg/**", "**/.env", "**/.env.*", "**/*.pem", "**/id_rsa*"]
FS_ALLOW_READ = ["**/.env.example", "**/.env.sample", "**/.env.template"]  # exceptions to FS_DENY_READ


def home_dir() -> str:
    return os.environ.get("HOME") or os.path.expanduser("~")


def _expand(p: str) -> str:
    """~ and $HOME at the start of p; on Windows also the MSYS form /c/x -> C:/x. No cwd, no symlinks."""
    if p == "~" or p.startswith("~/") or p.startswith("~\\"):
        p = home_dir() + p[1:]
    else:
        m = _HOME_VAR.match(p)
        if m:
            p = home_dir() + p[m.end():]
    if IS_NT:
        m = _MSYS_DRIVE.match(p)
        if m:
            p = m.group(1).upper() + ":" + p[2:]
            if len(p) == 2:
                p += "/"
    return p


def _real(path: str) -> str:
    """realpath that also works when the end of the path does not exist: the nearest existing ancestor is resolved."""
    if len(path) > 3:
        path = path.rstrip("/\\")
    head, tail = path, []
    while not os.path.lexists(head):
        parent, name = os.path.split(head)
        if parent == head or not name:
            break
        tail.append(name)
        head = parent
    real = os.path.realpath(head)
    return os.path.normpath(os.path.join(real, *reversed(tail))) if tail else real


def resolve_path(p: str, cwd: str) -> str:
    """Absolute, symlink-free, "/"-separated form of p: ~ $HOME and /c/x are expanded, a relative p is taken from cwd,
    `..` is followed, and a path that does not exist yet is resolved through its nearest existing directory."""
    return _real(os.path.join(cwd, _expand(p))).replace("\\", "/")


def _cmp(p: str) -> str:
    p = p.replace("\\", "/").rstrip("/")
    return p.lower() if IS_NT else p


def same_or_under(path: str, root: str) -> bool:
    a, r = _cmp(path), _cmp(root)
    return a == r or a.startswith(r + "/")


class RepoInfo:
    """The repository around cwd: `top` (work tree root, "/"-separated) and `common` (its shared .git directory).

    Outside any repository the cwd is the project root and `common` is "".
    """

    def __init__(self, cwd: str) -> None:
        self.cwd = cwd
        rc, out = git(["rev-parse", "--show-toplevel", "--git-common-dir"], cwd=cwd)
        parts = out.split("\n") if rc == 0 else []
        if len(parts) >= 2 and parts[0]:
            self.top = resolve_path(parts[0], cwd)
            self.common = resolve_path(parts[1], cwd)
        else:
            self.top = resolve_path(".", cwd)
            self.common = ""

    def in_repo(self, path: str) -> bool:
        """path (from resolve_path) is under the work tree, or in a worktree that shares this repository's .git."""
        if same_or_under(path, self.top):
            return True
        if not self.common:
            return False
        d = path
        while not os.path.isdir(d):
            parent = os.path.dirname(d)
            if parent == d:
                return False
            d = parent
        rc, out = git(["rev-parse", "--git-common-dir"], cwd=d)
        return rc == 0 and bool(out) and _cmp(resolve_path(out, d)) == _cmp(self.common)


# made again by a tool: deleting them loses nothing, even though git does not have them
_REGENERABLE = ("__pycache__", "*.pyc", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".hypothesis", ".tox", ".nox", ".venv", "venv",
                "node_modules", "dist", "build", "htmlcov", "*.egg-info", ".coverage", ".coverage.*", "coverage.xml")


def holds(folder: str, names: list[str]) -> bool:
    """A file or directory below folder has one of the names; True as well when there is too much to look through."""
    seen = 0
    for _, dirs, files in os.walk(folder):
        if any(fnmatch.fnmatch(x, n) for x in dirs + files for n in names):
            return True
        seen += len(files) + 1
        if seen > 20000:
            return True
    return False


def unrecoverable(path: str, whole: bool = True, each: bool = False) -> list[str]:
    """What git could not restore if `path` (absolute, existing, in a repository) were deleted: ignored, untracked and modified files.
    whole=False: files in it go, the directory itself (and a .git in it) stays. each=True: names what an ignore rule matches, where git
    otherwise names a parent directory when it holds nothing else."""
    def regenerable(p: str) -> bool:
        return any(fnmatch.fnmatchcase(part, pat) for part in p.strip("/").split("/") for pat in _REGENERABLE)

    if whole and os.path.lexists(os.path.join(path, ".git")):
        return [f"{os.path.basename(path)}/ (a git repository with its history)"]
    is_dir = os.path.isdir(path)
    cwd = path if is_dir else os.path.dirname(path)
    rc, top = git(["rev-parse", "--show-toplevel"], cwd=cwd)
    if rc != 0 or regenerable(path[len(resolve_path(top, cwd)):]):
        return []
    how = ["--ignored=matching", "--untracked-files=all"] if each else ["--ignored", "--untracked-files=normal"]
    _, out = git(["status", "--porcelain", "-z", *how, "--", "." if is_dir else os.path.basename(path)], cwd=cwd)
    found = []
    entries = iter(out.split("\0"))
    for e in entries:
        code, name = e[:2], e[3:]
        if "R" in code or "C" in code:
            next(entries, None)   # the old name
        if not name or regenerable(name) or code.strip() == "D":
            continue
        found.append(f"{name} ({'ignored by git' if code == '!!' else 'not committed'})")
    return found


# in a worktree, but no loss with it: the kit's own state, and settings copied from the main checkout
_KIT_STATE = (".agentkit/state", ".agentkit/logs", ".agentkit/cache", ".agentkit/tmp", ".agentkit/coverage.xml", ".claude/settings.local.json")


def worktree_losses(top: str) -> list[str]:
    """What deleting the worktree `top` would lose for good, ignored files included: `git worktree remove` does not mention those."""
    if not os.path.isdir(top):
        return []
    notes = str(Config.from_file(os.path.join(top, ".agentkit.json")).cfg("notes.dir", "notes")).strip("/\\") or "notes"
    ours = (*_KIT_STATE, f"{notes}/tasks")
    return [x for x in unrecoverable(top, whole=False, each=True) if not any((x.rsplit(" (", 1)[0].rstrip("/") + "/").startswith(o + "/") for o in ours)]


def resolve_pattern(pat: str, base: str) -> str:
    """A fs.* glob with {tmp}, ~ and $HOME expanded; a relative one is taken from base; the part before the
    first wildcard goes through realpath, so /tmp/** still matches where /tmp is a symlink (macOS)."""
    pat = pat.replace("{tmp}", tempfile.gettempdir()).replace("{claude}", os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude")
    pat = _expand(pat).replace("\\", "/")
    if pat.startswith("*"):
        return pat
    if IS_NT and pat.startswith("/") and not pat.startswith("//") and base[1:2] == ":":
        pat = base[:2] + pat  # a pattern with no drive letter (/tmp/**) means the drive of the repo
    if not _ABS_PATTERN.match(pat):
        pat = base.rstrip("/") + "/" + pat
    cuts = [pat.find(c) for c in _GLOB_CHARS if c in pat]
    if not cuts:
        return _real(pat).replace("\\", "/")
    prefix = pat[:pat.rfind("/", 0, min(cuts)) + 1]
    return _real(prefix).replace("\\", "/").rstrip("/") + "/" + pat[len(prefix):]


class FsRules:
    """The fs.* settings of a config, resolved against the repository `repo`."""

    def __init__(self, cfg: Config, repo: RepoInfo) -> None:
        self.cfg = cfg
        self.repo = repo
        self._cache: dict[str, list[str]] = {}

    def patterns(self, key: str, default: list[str]) -> list[str]:
        if key not in self._cache:
            self._cache[key] = [resolve_pattern(p, self.repo.top) for p in self.cfg.cfg_list("fs." + key, default)]
        return self._cache[key]

    def matches(self, key: str, default: list[str], path: str) -> bool:
        p = path.lower() if IS_NT else path
        return any(glob_match(pat.lower() if IS_NT else pat, p) for pat in self.patterns(key, default))

    def allows_write(self, path: str) -> bool:
        if self.matches("allow_write", FS_ALLOW_WRITE, path):
            return True
        p = path.lower() if IS_NT else path
        pats = [resolve_pattern(x, self.repo.top) for x in FS_ALWAYS_WRITE]
        return any(glob_match(x.lower() if IS_NT else x, p) for x in pats)

    def denies_read(self, path: str) -> bool:
        return self.matches("deny_read", FS_DENY_READ, path) and not self.matches("allow_read", FS_ALLOW_READ, path)

    def outside_policy(self) -> str:
        """fs.outside_repo_write: "block" | anything else means "ask"."""
        return "block" if self.cfg.cfg("fs.outside_repo_write", "ask") == "block" else "ask"


# what a clean-up or an ignore rule of one's own touches; everything else in the git directory is git's
_GIT_HARMLESS = re.compile(r"info/exclude|(.*/)?[\w.-]+\.lock|(COMMIT_EDIT|MERGE_|SQUASH_)MSG")


def _in_git_dir(path: str, repo: RepoInfo) -> Optional[str]:
    """path relative to the git directory of repo ("" for the directory itself), None when it lies elsewhere."""
    for d in (repo.common, f"{repo.top}/.git"):
        if d and same_or_under(path, d):
            return path[len(d):].strip("/")
    return None


def write_decision(path: str, repo: RepoInfo, cfg: Config, rules: Optional[FsRules] = None) -> Decision:
    """A write or delete of path (absolute, from resolve_path): free in the repo and in fs.allow_write, else fs.outside_repo_write."""
    if _cmp(path) == _cmp(f"{repo.top}/{APPROVALS}"):
        return _block(f"BLOCK: {APPROVALS} records what the user approved; only their answer writes it. "
                      "Ask with AskUserQuestion (header \"Approvals\").")
    rules = rules or FsRules(cfg, repo)
    if repo.in_repo(path):
        inside = _in_git_dir(path, repo)
        if inside is not None and not _GIT_HARMLESS.fullmatch(inside):
            what = "the git hooks, which check every commit" if inside.startswith("hooks") else "git's own data, which holds the history"
            return Decision("ask", f"Change in {path}: {what}. Approve only if the user asked for it.", f"write:{path}")
        if rules.matches("ask_write", FS_ASK_WRITE, path):
            return Decision("ask", f"Change of {path}: it sets what the guards and hooks do (fs.ask_write). Approve only if the user asked for it.", f"write:{path}")
        return ALLOW
    if rules.allows_write(path):
        return ALLOW
    if rules.outside_policy() == "block":
        return _block(f"BLOCK: write outside the repo: {path} (fs.outside_repo_write=block). "
                      "Work inside the repo, or ask the user to add the path to fs.allow_write.")
    return Decision("ask", f"Write outside the repo: {path} (fs.outside_repo_write=ask). Approve only if the user asked for it.", f"write:{path}")


# ---------------------------------------------------------------- approvals given in advance, the running wave, the log
STATE = ".agentkit/state"
APPROVALS = STATE + "/approvals.json"   # what the user approved: written by plan.py hook from their answer, never by the agent
DEFERRED = STATE + "/deferred.jsonl"    # what a subagent was refused; wave.py finish lists it
RUN_STATE = STATE + "/run.json"         # the wave that is running (wave.py)
GUARD_LOG = ".agentkit/logs/guard.jsonl"
APPROVAL_HOURS = 24
WAVE_HOURS = 3                          # a wave nobody touched for this long counts as abandoned
GRANT_RE = re.compile(r"(push|commit|merge|write|delete|git):([^\s`]+)")


def _load_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _state_file(top: str, rel: str) -> str:
    """top/rel with its directory made and kept out of git."""
    path = os.path.join(top, rel)
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    ignore = os.path.join(d, ".gitignore")
    if not os.path.exists(ignore):
        with open(ignore, "w", encoding="utf-8", newline="") as f:
            f.write("*\n")
    return path


def _entries(top: str) -> list[dict]:
    """The approvals that have not expired."""
    data = _load_json(os.path.join(top, APPROVALS))
    now = time.time()
    return [e for e in data if isinstance(e, dict) and isinstance(e.get("grant"), str)
            and now - float(e.get("at") or 0) < APPROVAL_HOURS * 3600] if isinstance(data, list) else []


def add_grants(top: str, session: str, text: str) -> list[str]:
    """Record the approvals named in text (`push:main, write:~/x/**`); returns them."""
    found = list(dict.fromkeys(m[0].rstrip(",;.") for m in GRANT_RE.finditer(text)))
    if found:
        keep = [e for e in _entries(top) if e["grant"] not in found or e.get("session") != session]
        keep += [{"grant": g, "session": session, "at": int(time.time())} for g in found]
        with open(_state_file(top, APPROVALS), "w", encoding="utf-8", newline="") as f:
            f.write(json.dumps(keep, indent=1, ensure_ascii=False) + "\n")
    return found


def load_grants(top: str, session: str) -> list[str]:
    """The approvals of this session (all of them when the caller has no session: argument mode)."""
    return [e["grant"] for e in _entries(top) if not session or not e.get("session") or e["session"] == session]


def session_grants(top: str, session: str) -> list[str]:
    """The approvals the user gave in exactly this session; without a session id none, because nothing shows whose they are."""
    try:
        return [e["grant"] for e in _entries(top) if session and e.get("session") == session]
    except (TypeError, ValueError, OverflowError):  # a time that is not a number
        return []


def grant_covers(grants: list[str], wanted: str, top: str) -> bool:
    kind, _, value = wanted.partition(":")
    for g in grants:
        k, _, pat = g.partition(":")
        if k != kind:
            continue
        if kind in ("write", "delete"):
            full = resolve_pattern(pat, top)
            if glob_match(_cmp(full), _cmp(value)) or (not any(c in pat for c in _GLOB_CHARS) and same_or_under(value, full)):
                return True
        elif glob_match(pat, value):
            return True
    return False


def running_steps(top: str) -> list[int]:
    """The plan steps that subagents are working on right now ([] when no wave runs)."""
    data = _load_json(os.path.join(top, RUN_STATE))
    if not isinstance(data, dict):
        return []
    at, running = data.get("updated"), data.get("running")
    if not isinstance(at, (int, float)) or not isinstance(running, list) or time.time() - at > WAVE_HOURS * 3600:
        return []
    return [n for n in running if isinstance(n, int)]


def _append(top: str, rel: str, entry: dict) -> None:
    """One JSON line; only in a repository that has the kit, and never a reason to fail."""
    if not os.path.isdir(os.path.join(top, ".agentkit")):
        return
    try:
        path = _state_file(top, rel)
        if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
            os.replace(path, path + ".1")
        with open(path, "a", encoding="utf-8", newline="") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def settle(d: Decision, cfg: Config, top: str, data: Optional[dict]) -> Decision:
    """The answer to give for d. data: the hook JSON, None in argument mode.

    A question a subagent raises would stop the whole wave until somebody answers it. It is refused instead, and kept
    for the end (guards.subagent_ask = "ask" brings the question back). Every ask and block goes to GUARD_LOG.
    """
    d = finalize(d)
    agent = str((data or {}).get("agent_type") or (data or {}).get("agent_id") or "")
    if d.kind == "ask" and (data or {}).get("agent_id") and cfg.cfg("guards.subagent_ask", "defer") != "ask":
        _append(top, DEFERRED, {"at": int(time.time()), "agent": agent, "what": d.message, "grant": d.grant})
        need = f" It needs the approval `{d.grant}`." if d.grant else ""
        d = Decision("block", f"BLOCK (not approved in advance): {d.message}{need} Leave this action out, finish the rest of your step "
                              "and name it in your report; the user decides at the end.", d.grant)
    if data is not None and d.kind != "allow":
        _append(top, GUARD_LOG, {"at": int(time.time()), "kind": d.kind, "agent": agent, "what": d.message.split("\n")[0][:300]})
    return d


def cmd_stats(args: list[str]) -> int:
    """What the guards asked and blocked in this repository, most frequent first."""
    top = RepoInfo(os.getcwd()).top
    count: dict[tuple[str, str], int] = {}
    for name in (GUARD_LOG + ".1", GUARD_LOG):
        try:
            with open(os.path.join(top, name), encoding="utf-8") as f:
                for line in f:
                    e = json.loads(line)
                    key = (e["kind"], re.split(r": (?=[A-Za-z]:/|/|\$)", e["what"])[0][:110])
                    count[key] = count.get(key, 0) + 1
        except (OSError, ValueError, KeyError):
            continue
    rows = sorted(count.items(), key=lambda x: -x[1])
    _out(sys.stdout, "".join(f"{n:>4} {k[0]:<5} {k[1]}\n" for k, n in rows) or "the guards asked and blocked nothing yet\n")
    return 0


# ---------------------------------------------------------------- command line
USAGE = ("usage: guard.py bash [COMMAND...]\n  no COMMAND: read the Claude Code PreToolUse JSON from stdin\n"
         "       guard.py edit [PATH]\n  no PATH: read the Claude Code PreToolUse JSON (file_path or notebook_path, cwd) from stdin\n"
         "       guard.py stats\n")
NOT_HOOK_JSON = "guard-git: stdin is not Claude Code hook JSON. Pass the command as arguments instead."
NOT_HOOK_JSON_EDIT = "guard-fs: stdin is not Claude Code hook JSON. Pass the path as an argument instead."


def _out(stream: Any, text: str) -> None:
    """Write text to a stream as UTF-8 bytes whatever the console encoding is."""
    stream.buffer.write(text.encode("utf-8"))
    stream.flush()


def hook_command(raw: bytes) -> Optional[str]:
    """The Bash command of a PreToolUse payload (.tool_input.command), "" when there is none; None when raw is not JSON.

    Follows `jq -e .` and `jq -r '.tool_input.command // empty'`: null/false (or empty) input is not valid,
    a missing, null or false command is "", other values are printed the way jq's tostring does.
    """
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except ValueError:
        return None
    if data is None or data is False:
        return None
    tool_input = data.get("tool_input") if isinstance(data, dict) else None
    cmd = tool_input.get("command") if isinstance(tool_input, dict) else None
    if cmd is None or cmd is False:
        return ""
    return _jq_tostring(cmd).replace("\r", "").replace("\x00", "").rstrip("\n")


def ask_json(reason: str) -> str:
    payload = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "ask", "permissionDecisionReason": reason}}
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"


# a command without any of these has nothing for the rules to judge: git, verify, a redirect, a path-like word, a writing program
_RELEVANT = re.compile(r"git|verify|\bvf\b|>|[/\\~.]|\b(gh|find|xargs|rm|rmdir|mv|cp|ln|touch|mkdir|chmod|chown|chgrp|truncate|tee|dd|install|sed|perl|cd|shred|unlink)\b")


def cmd_bash(args: list[str]) -> int:
    """Judge a shell command given as arguments (BLOCK = exit 1) or as hook JSON on stdin (BLOCK = exit 2)."""
    block_rc = 1 if args else 2
    cfg = load_config()  # may warn on stderr, before anything is read (as sourcing lib.sh did)
    cwd: Optional[str] = None
    ps = False
    if args:
        cmd = " ".join(args)
    else:
        raw = sys.stdin.buffer.read()
        ps = (hook_payload(raw) or {}).get("tool_name") == "PowerShell"
        parsed = hook_command(raw)
        if parsed is None:
            _out(sys.stderr, NOT_HOOK_JSON + "\n")
            return block_rc
        cmd = parsed
        cwd = _jq_tostring((hook_payload(raw) or {}).get("cwd") or "") or None
    if not ps and not _RELEVANT.search(cmd):  # nothing to judge: skip the git calls
        return 0
    data = None if args else hook_payload(raw) or {}
    where = cwd if cwd and os.path.isdir(cwd) else None
    shared = bool(data and data.get("agent_id") and "git" in cmd and len(running_steps(RepoInfo(where or os.getcwd()).top)) > 1)
    judge = Judge(cfg, current_branch(where) if "git" in cmd.lower() else "", cwd, str((data or {}).get("session_id") or ""), shared)
    judge.scan(cmd, 0, ps)
    d = judge.decision()
    if d.kind != "allow":
        d = settle(d, cfg, judge.repo().top, data)
    if d.kind == "block":
        _out(sys.stderr, d.message + "\n")
        return block_rc
    if d.kind == "ask":
        _out(sys.stdout, ask_json(d.message))
    return 0


def hook_payload(raw: bytes) -> Optional[dict]:
    """The PreToolUse JSON object; {} when it is valid JSON but not an object, None when it is not JSON (or null/false)."""
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except ValueError:
        return None
    if data is None or data is False:
        return None
    return data if isinstance(data, dict) else {}


def cmd_edit(args: list[str]) -> int:
    """Judge the file an Edit/Write/MultiEdit/NotebookEdit is about to change: given as an argument or as hook JSON on stdin."""
    block_rc = 1 if args else 2
    data: Optional[dict] = None
    if args:
        path, cwd = args[0], os.getcwd()
    else:
        data = hook_payload(sys.stdin.buffer.read())
        if data is None:
            _out(sys.stderr, NOT_HOOK_JSON_EDIT + "\n")
            return block_rc
        tool_input = data.get("tool_input")
        tool_input = tool_input if isinstance(tool_input, dict) else {}
        path = _jq_tostring(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
        cwd = _jq_tostring(data.get("cwd") or "") or os.getcwd()
    if not path:
        return 0
    repo = RepoInfo(cwd)
    cfg = load_config(root=repo.top)
    d = write_decision(resolve_path(path, cwd), repo, cfg)
    if d.kind == "ask" and grant_covers(load_grants(repo.top, str((data or {}).get("session_id") or "")), d.grant, repo.top):
        d = ALLOW
    if d.kind != "allow":
        d = settle(d, cfg, repo.top, data)
    if d.kind == "block":
        _out(sys.stderr, d.message + "\n")
        return block_rc
    if d.kind == "ask":
        _out(sys.stdout, ask_json(d.message))
    return 0


SUBCOMMANDS = {
    "bash": cmd_bash,
    "edit": cmd_edit,
    "stats": cmd_stats,
}


def main(argv: Optional[list[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    handler = SUBCOMMANDS.get(argv[0]) if argv else None
    if handler is None:
        _out(sys.stderr, USAGE)
        return 1
    try:
        return handler(argv[1:])
    except Exception as e:  # Claude Code runs the command when a hook dies with exit 1: a crash of the guard must not be a yes
        if len(argv) > 1 or handler is cmd_stats:
            raise
        _out(sys.stdout, ask_json(f"The guard failed on this call ({type(e).__name__}: {str(e)[:120]}), so nothing was checked. Read it before you approve."))
        return 0


if __name__ == "__main__":
    sys.exit(main())
