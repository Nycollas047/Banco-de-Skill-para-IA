#!/usr/bin/env python3
"""Point at loop patterns in Python files that often waste work. Static guesses, not measurements."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

REPEATED = {
    "re.compile": "compile the pattern once, outside the loop",
    "open": "check whether the file can be opened once",
    "json.loads": "check whether the same text is parsed again",
    "copy.deepcopy": "check whether a full copy is needed each time",
    "sorted": "check whether sorting once before the loop is enough",
}
LOOPS = (ast.For, ast.AsyncFor, ast.While)
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return f"{func.value.id}.{func.attr}"
    return ""


def assigned_kinds(tree: ast.AST) -> tuple[set[str], set[str]]:
    lists, strings = set(), set()
    pending = list(ast.iter_child_nodes(tree))
    while pending:
        node = pending.pop()
        if isinstance(node, SCOPES):
            continue
        pending.extend(ast.iter_child_nodes(node))
        if not isinstance(node, ast.Assign):
            continue
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        value = node.value
        if isinstance(value, (ast.List, ast.ListComp)) or (isinstance(value, ast.Call) and call_name(value) == "list"):
            lists.update(names)
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            strings.update(names)
    return lists, strings


def analyze(source: str) -> list[dict]:
    tree = ast.parse(source)
    found: set[tuple[int, str, str]] = set()

    def visit(node: ast.AST, depth: int, lists: set, strings: set) -> None:
        if isinstance(node, SCOPES):
            depth = 0
            # Names are judged inside their own function, not across the whole file.
            lists, strings = assigned_kinds(node)
        if depth:
            if isinstance(node, ast.Call):
                name = call_name(node)
                if name in REPEATED:
                    found.add((node.lineno, f"{name} inside a loop", REPEATED[name]))
                first_is_zero = bool(node.args) and isinstance(node.args[0], ast.Constant) and node.args[0].value == 0
                if name.endswith((".insert", ".pop")) and first_is_zero:
                    found.add((node.lineno, "insert or pop at the front inside a loop", "consider collections.deque"))
            if isinstance(node, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
                for target in node.comparators:
                    if isinstance(target, ast.Name) and target.id in lists:
                        found.add((node.lineno, f"membership test on list '{target.id}' inside a loop",
                                   "consider a set if order and duplicates do not matter"))
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id in strings \
                    and isinstance(node.op, ast.Add):
                found.add((node.lineno, f"string '{node.target.id}' grows with += inside a loop",
                           "consider collecting parts and joining once"))
        inner = depth + 1 if isinstance(node, LOOPS) else depth
        for field, value in ast.iter_fields(node):
            # A for loop's iterable is evaluated once, so it is not "inside" the loop.
            level = depth if isinstance(node, (ast.For, ast.AsyncFor)) and field in ("iter", "target", "orelse") else inner
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    visit(child, level, lists, strings)

    visit(tree, 0, *assigned_kinds(tree))
    return [{"line": line, "pattern": pattern, "suggestion": hint, "evidence": "static_hypothesis"}
            for line, pattern, hint in sorted(found)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="Python files or folders")
    args = parser.parse_args(argv)
    files: list[Path] = []
    for path in args.paths:
        files.extend(sorted(path.rglob("*.py")) if path.is_dir() else [path])
    report = {"files_checked": 0, "findings": [], "skipped": [],
              "note": "hypotheses from source text only; measure before claiming any saving"}
    for file in files:
        try:
            findings = analyze(file.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError, RecursionError) as exc:
            report["skipped"].append({"file": str(file), "reason": type(exc).__name__})
            continue
        report["files_checked"] += 1
        report["findings"].extend({"file": str(file), **item} for item in findings)
    print(json.dumps(report, indent=2))
    return 0 if report["files_checked"] else 2


if __name__ == "__main__":
    sys.exit(main())
