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
COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
MUTATORS = {"append", "extend", "insert", "add", "update", "pop", "remove", "clear"}
SKIPPED_FOLDERS = {".git", ".venv", "venv", "node_modules", "__pycache__", "site-packages", "build", "dist"}


def import_aliases(tree: ast.AST) -> dict[str, str]:
    """Map local names to their real dotted names, so `import numpy as np` reads as numpy."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update({a.asname: a.name for a in node.names if a.asname})
        elif isinstance(node, ast.ImportFrom) and node.module:
            aliases.update({a.asname or a.name: f"{node.module}.{a.name}" for a in node.names})
    return aliases


def call_name(node: ast.Call, aliases: dict | None = None) -> str:
    aliases = aliases or {}
    func = node.func
    if isinstance(func, ast.Name):
        return aliases.get(func.id, func.id)
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return f"{aliases.get(func.value.id, func.value.id)}.{func.attr}"
    return ""


def _is_list_annotation(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Subscript):
        node = node.value
    return isinstance(node, ast.Name) and node.id in {"list", "List"}


def assigned_kinds(tree: ast.AST) -> tuple[set[str], set[str]]:
    lists, strings = set(), set()
    arguments = getattr(tree, "args", None)
    if isinstance(arguments, ast.arguments):
        for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs:
            if _is_list_annotation(arg.annotation):
                lists.add(arg.arg)
    pending = list(ast.iter_child_nodes(tree))
    while pending:
        node = pending.pop()
        if isinstance(node, SCOPES):
            continue
        pending.extend(ast.iter_child_nodes(node))
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
            if _is_list_annotation(node.annotation):
                lists.update(names)
        else:
            continue
        value = node.value
        if isinstance(value, (ast.List, ast.ListComp)) or (isinstance(value, ast.Call) and call_name(value) == "list"):
            lists.update(names)
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            strings.update(names)
    return lists, strings


def names_in(node: ast.AST) -> set[str]:
    return {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}


def changed_in(loop: ast.AST) -> tuple[set[str], set[str]]:
    """Names whose value changes between iterations, and those rebound from scratch inside the loop."""
    changed, rebound = set(), set()
    for node in ast.walk(loop):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            changed.add(node.id)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            changed |= names_in(node.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATORS:
            changed |= names_in(node.func.value)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id not in names_in(node.value or target):
                    rebound.add(target.id)
                elif isinstance(target, ast.Name) and node.value is None:
                    rebound.add(target.id)
    return changed, rebound


def analyze(source: str) -> list[dict]:
    tree = ast.parse(source)
    aliases = import_aliases(tree)
    found: set[tuple[int, str, str]] = set()

    def check(node: ast.AST, state: dict) -> None:
        line = getattr(node, "lineno", 0)
        lists, strings = state["lists"], state["strings"]
        if isinstance(node, ast.Call):
            name = call_name(node, aliases)
            arguments = [*node.args, *(k.value for k in node.keywords)]
            # Different input on each iteration, or a call that only builds an error message, is not repeated work.
            varies = any(names_in(a) & state["changed"] for a in arguments)
            if name in REPEATED and not varies and not state["raising"]:
                found.add((line, f"{name} inside a loop", REPEATED[name]))
            if name == "numpy.append":
                found.add((line, "numpy.append inside a loop", "each call copies the array; collect in a list and join once"))
            first_is_zero = bool(node.args) and isinstance(node.args[0], ast.Constant) and node.args[0].value == 0
            if name.endswith((".insert", ".pop")) and first_is_zero:
                found.add((line, "insert or pop at the front inside a loop", "consider collections.deque"))
        if isinstance(node, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
            for target in node.comparators:
                if isinstance(target, ast.Name) and target.id in lists:
                    found.add((line, f"membership test on list '{target.id}' inside a loop",
                               "consider a set if order and duplicates do not matter"))
        grown = None
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and isinstance(node.op, ast.Add):
            grown = node.target.id
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.Add):
            left = node.value.left
            while isinstance(left, ast.BinOp):
                left = left.left
            if isinstance(left, ast.Name) and left.id == node.targets[0].id:
                grown = left.id
        if grown in strings and grown not in state["rebound"]:
            found.add((line, f"string '{grown}' grows with += inside a loop", "consider collecting parts and joining once"))

    def visit(node: ast.AST, state: dict) -> None:
        if isinstance(node, SCOPES):
            # Names are judged inside their own function, not across the whole file.
            lists, strings = assigned_kinds(node)
            state = {"depth": 0, "lists": lists, "strings": strings, "changed": set(), "rebound": set(), "raising": False}
        if isinstance(node, ast.Raise):
            state = {**state, "raising": True}
        if state["depth"]:
            check(node, state)
        if isinstance(node, LOOPS):
            changed, rebound = changed_in(node)
            inner = {**state, "depth": state["depth"] + 1, "changed": state["changed"] | changed,
                     "rebound": state["rebound"] | rebound}
            for field, value in ast.iter_fields(node):
                # A for loop's iterable is evaluated once, so it is not "inside" the loop.
                once = isinstance(node, (ast.For, ast.AsyncFor)) and field in ("iter", "target", "orelse")
                for child in value if isinstance(value, list) else [value]:
                    if isinstance(child, ast.AST):
                        visit(child, state if once else inner)
            return
        if isinstance(node, COMPREHENSIONS):
            targets = set().union(*(names_in(g.target) for g in node.generators))
            inner = {**state, "depth": state["depth"] + 1, "changed": state["changed"] | targets}
            visit(node.generators[0].iter, state)
            for index, generator in enumerate(node.generators):
                for child in [*generator.ifs, *([generator.iter] if index else [])]:
                    visit(child, inner)
            for child in ([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]):
                visit(child, inner)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, state)

    lists, strings = assigned_kinds(tree)
    visit(tree, {"depth": 0, "lists": lists, "strings": strings, "changed": set(), "rebound": set(), "raising": False})
    return [{"line": line, "pattern": pattern, "suggestion": hint, "evidence": "static_hypothesis"}
            for line, pattern, hint in sorted(found)]


def python_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*.py") if not SKIPPED_FOLDERS & set(p.relative_to(folder).parts[:-1]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="Python files or folders")
    args = parser.parse_args(argv)
    files: list[Path] = []
    for path in args.paths:
        files.extend(python_files(path) if path.is_dir() else [path])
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
