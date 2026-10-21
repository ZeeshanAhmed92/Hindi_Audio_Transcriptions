#!/usr/bin/env python3
"""Refuse commits (and pushes) that would put a secret in git.

Two .env backups holding the database password and an API key were committed on 2026-08-14 and reached GitHub
(2f2c5ae). This check stops the next one. It looks at:
  - file NAMES: .env and its copies (.env.bak*, .env.local; .env.example is fine), private keys, certificates,
    .pgpass, service-account / credential JSON;
  - ADDED LINES: private-key blocks, cloud and service tokens, passwords written into connection strings or
    assignments, and the actual secret values in this machine's .env (every *PASS*, *KEY*, *SECRET*, *TOKEN* value
    and the password inside PG_DSN), whatever the file.
It names the file, the line and the kind of secret, and never prints the value.

    python scripts/check_secrets.py                 staged changes (the pre-commit hook)
    python scripts/check_secrets.py --range A..B    the commits in A..B (the pre-push hook)

A line that must keep something that looks like a secret (a test fixture) can end with "secret-check: allow".
Install the hooks once per clone: scripts/install_git_hooks.sh"""
import os
import re
import subprocess
import sys

ROOT = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip() or "."

BLOCKED_NAMES = [
    (re.compile(r"(^|/)\.env(\.(?!example$)[^/]*)?$"), ".env file or a copy of one"),
    (re.compile(r"(^|/)\.pgpass$"), "Postgres password file"),
    (re.compile(r"\.(pem|key|p12|pfx|jks|keystore)$", re.I), "private key or certificate store"),
    (re.compile(r"(^|/)id_(rsa|dsa|ecdsa|ed25519)(\.pub)?$"), "SSH key"),
    (re.compile(r"(^|/)(.*credential.*|.*service[-_]?account.*|project-[0-9a-f-]{8,})\.json$", re.I),
     "cloud credential JSON"),
]

PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key block"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{35}"), "Google API key"),
    (re.compile(r"\bAQ\.[A-Za-z0-9_\-]{20,}"), "Google AI Studio key"),
    (re.compile(r"\bya29\.[A-Za-z0-9_\-]{20,}"), "Google OAuth token"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AWS access key"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"), "GitHub token"),
    (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}"), "OpenAI / Anthropic style key"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}"), "Slack token"),
    (re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^:/\s@]+:[^@\s]{4,}@"), "password in a database URL"),
    # password=<literal> in a DSN or an assignment; not password=%s / {pw} / $VAR / os.environ / ""
    (re.compile(r"(?i)\bpass(?:word|wd)?\s*[=:]\s*['\"]?(?![%{$<(\[]|os\.|env|none\b|null\b|\*+)[A-Za-z0-9!#&*+\-./@^_~]{8,}"),
     "password literal"),
    (re.compile(r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)\s*[=:]\s*['\"]"
                r"[A-Za-z0-9_\-./+=]{16,}['\"]"), "API key or token literal"),
]
ALLOW = "secret-check: allow"


def env_values():
    """{value: name} of the secrets in this checkout's .env (and the password inside PG_DSN)."""
    out = {}
    try:
        lines = open(os.path.join(ROOT, ".env"), encoding="utf-8").read().splitlines()
    except OSError:
        return out
    for ln in lines:
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", ln)
        if not m:
            continue
        name, val = m.group(1), m.group(2).strip().strip("'\"")
        if name == "PG_DSN":
            pm = re.search(r"(?:^|\s)password=(\S+)", val) or re.search(r"://[^:/\s@]+:([^@\s]+)@", val)
            if pm and len(pm.group(1)) >= 6:
                out[pm.group(1)] = "PG_DSN password"
        elif re.search(r"PASS|KEY|SECRET|TOKEN", name) and len(val) >= 8 and not re.fullmatch(r"[0-9.]+", val):
            out[val] = name
    return out


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout


def added_lines(diff):
    """(file, line number, text) of every added line in a unified diff."""
    path, n = None, 0
    for ln in diff.splitlines():
        if ln.startswith("+++ "):
            path = ln[6:] if ln.startswith("+++ b/") else None
        elif ln.startswith("@@"):
            m = re.search(r"\+(\d+)", ln)
            n = int(m.group(1)) if m else 0
        elif ln.startswith("+") and not ln.startswith("+++") and path:
            yield path, n, ln[1:]
            n += 1
        elif not ln.startswith("-"):
            n += 1


def check(names, diff, where):
    problems = []
    for f in names:
        for rx, what in BLOCKED_NAMES:
            if rx.search(f):
                problems.append(f"{where}{f}: {what} must not be committed (add it to .gitignore)")
    secrets_ = env_values()
    for path, n, text in added_lines(diff):
        if ALLOW in text or path.endswith("scripts/check_secrets.py"):
            continue
        for rx, what in PATTERNS:
            if rx.search(text):
                problems.append(f"{where}{path}:{n}: looks like a {what}")
                break
        for val, name in secrets_.items():
            if val in text:
                problems.append(f"{where}{path}:{n}: contains the value of {name} from .env")
    return problems


def main():
    args = sys.argv[1:]
    problems = []
    if args[:1] == ["--range"] and len(args) > 1:
        for c in git("rev-list", args[1]).split():
            names = git("show", "--pretty=", "--name-only", "--diff-filter=ACMR", c).split("\n")
            diff = git("show", "--pretty=", "--no-color", "--unified=0", "--diff-filter=ACMR", c)
            problems += check([n for n in names if n], diff, f"{c[:9]} ")
    else:
        names = git("diff", "--cached", "--name-only", "--diff-filter=ACMR").split("\n")
        diff = git("diff", "--cached", "--no-color", "--unified=0", "--diff-filter=ACMR")
        problems = check([n for n in names if n], diff, "")
    if problems:
        print("secret check: refused. Nothing was committed or pushed.", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        print(f'Remove the secret (or unstage the file). A deliberate test value: end its line with "{ALLOW}".',
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
