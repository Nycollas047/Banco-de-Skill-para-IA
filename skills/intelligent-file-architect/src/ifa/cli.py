"""Command-line interface for inspection and explicitly requested operations."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from .architecture import BUILTIN_PROFILES, apply_architecture, plan_architecture
from .environment import inspect_environment
from .operations import OperationError, OperationManager
from .organizer import enclosing_project, plan_organization, plan_renames
from .scanner import scan_files
from .scaffolder import TEMPLATE_IDS, scaffold


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ifa", description="Safe, auditable file organization")
    sub = parser.add_subparsers(dest="command", required=True)

    environment = sub.add_parser("environment", help="inspect platform and selected filesystem")
    environment.add_argument("root", type=Path)

    scan = sub.add_parser("scan", help="scan metadata without modifying files")
    scan.add_argument("root", type=Path)
    scan.add_argument("--include-hidden", action="store_true")

    plan = sub.add_parser("plan", help="show a dry-run category organization plan")
    plan.add_argument("root", type=Path)
    plan.add_argument("--include-hidden", action="store_true")
    plan.add_argument("--recursive", action="store_true", help="also plan files inside subfolders")

    rename = sub.add_parser("rename", help="normalize filenames without inventing descriptions")
    rename.add_argument("root", type=Path)
    rename.add_argument("--apply", action="store_true", help="required to perform renames")
    rename.add_argument("--include-hidden", action="store_true")
    rename.add_argument("--recursive", action="store_true", help="also rename files inside subfolders")

    structure = sub.add_parser("structure", help="plan or create a directory profile")
    structure.add_argument("root", type=Path)
    structure.add_argument("--profile", choices=(*BUILTIN_PROFILES, "custom"), required=True)
    structure.add_argument("--from-json", type=Path)
    structure.add_argument("--apply", action="store_true", help="required to create directories")

    organize = sub.add_parser("organize", help="apply safe category moves")
    organize.add_argument("root", type=Path)
    organize.add_argument("--apply", action="store_true", help="required to perform moves")
    organize.add_argument("--include-hidden", action="store_true")
    organize.add_argument("--recursive", action="store_true", help="also move files out of subfolders (flattens the tree)")
    for command in (plan, organize):
        command.add_argument("--map", type=Path, help='JSON object {"file": "Folder"} chosen after reading the files; "." keeps a file')
    for command in (plan, organize, rename):
        command.add_argument("--allow-project", action="store_true", help="move or rename files even inside a code project")

    undo = sub.add_parser("undo", help="roll back every move of the latest run")
    undo.add_argument("root", type=Path)
    undo.add_argument("--skip-failed", action="store_true", help="give up on files that cannot be restored in this run")

    rollback = sub.add_parser("rollback", help="reverse one unchanged operation")
    rollback.add_argument("root", type=Path)
    rollback.add_argument("operation_id")

    recover = sub.add_parser("recover", help="reconcile interrupted manifest operations")
    recover.add_argument("root", type=Path)

    project = sub.add_parser("scaffold", help="create a bundled project template")
    project.add_argument("template", choices=TEMPLATE_IDS)
    project.add_argument("destination", type=Path)
    project.add_argument("--name", required=True)
    return parser


def _organization(args: argparse.Namespace):
    overrides, ignore = None, set()
    if args.map:
        overrides = json.loads(args.map.expanduser().read_text(encoding="utf-8"))
        if not isinstance(overrides, dict) or not all(isinstance(value, str) for value in overrides.values()):
            raise ValueError("--map must be a JSON object of file to folder")
        root, map_file = args.root.expanduser().resolve(), args.map.expanduser().resolve()
        if map_file.is_relative_to(root):
            ignore.add(map_file.relative_to(root).as_posix())
    return plan_organization(args.root, include_hidden=args.include_hidden, recursive=args.recursive,
                             overrides=overrides, allow_project=args.allow_project, ignore=ignore)


def _project_refusal(plan, args: argparse.Namespace) -> bool:
    """Warn about a code project; True when nothing may be changed."""
    if not any(item.status == "project_root" for item in plan):
        return False
    print(f"ifa: {args.root} is part of a code project ({enclosing_project(args.root.expanduser().resolve())}). "
          "Moving or renaming its files can break it. Use --allow-project only if the user confirms.", file=sys.stderr)
    return True


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "environment":
            print(json.dumps(inspect_environment(args.root), ensure_ascii=False, indent=2))
        elif args.command == "scan":
            print(json.dumps([item.to_dict() for item in scan_files(args.root, include_hidden=args.include_hidden)], ensure_ascii=False, indent=2))
        elif args.command == "plan":
            plan = _organization(args)
            print(json.dumps([item.to_dict() for item in plan], ensure_ascii=False, indent=2))
            _project_refusal(plan, args)
        elif args.command == "rename":
            plan = plan_renames(args.root, include_hidden=args.include_hidden, recursive=args.recursive,
                                allow_project=args.allow_project)
            if not args.apply:
                print(json.dumps([item.to_dict() for item in plan], ensure_ascii=False, indent=2))
                _project_refusal(plan, args)
                return 0
            if _project_refusal(plan, args):
                return 2
            manager = OperationManager(args.root)
            manager.batch_id = f"run-{uuid.uuid4().hex}"
            manager.record_run()
            renamed = 0
            done: list[dict[str, str]] = []
            failed: list[dict[str, str]] = []
            skipped: list[dict[str, str]] = []
            for item in plan:
                if item.status != "ready":
                    skipped.append(item.to_dict())
                    if item.status == "collision":
                        manager.record_conflict("rename", item.source, item.destination, "normalized filename is occupied")
                    continue
                try:
                    manager.move_file(item.source, item.destination)
                    renamed += 1
                    done.append({"from": item.source, "to": item.destination})
                except OperationError as exc:
                    failed.append({"source": item.source, "error": str(exc)})
            print(json.dumps({"renamed": renamed, "files": done, "undo": f'ifa undo "{args.root}"', "failed": failed, "skipped": skipped, "manifest": str(manager.manifest)}, ensure_ascii=False, indent=2))
            return 1 if failed else 0
        elif args.command == "structure":
            if args.apply:
                result = apply_architecture(args.root, args.profile, args.from_json)
            else:
                result = [item.to_dict() for item in plan_architecture(args.root, args.profile, args.from_json)]
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "organize":
            if not args.apply:
                print("Dry run: add --apply to perform the listed moves.")
                plan = _organization(args)
                print(json.dumps([item.to_dict() for item in plan], ensure_ascii=False, indent=2))
                _project_refusal(plan, args)
                return 0
            manager = OperationManager(args.root)
            manager.batch_id = f"run-{uuid.uuid4().hex}"
            plan = _organization(args)
            if _project_refusal(plan, args):
                return 2
            manager.record_run()
            moved = 0
            done: list[dict[str, str]] = []
            failed: list[dict[str, str]] = []
            skipped: list[dict[str, str]] = []
            for item in plan:
                if item.status != "ready":
                    skipped.append(item.to_dict())
                    if item.status == "collision":
                        manager.record_conflict("move", item.source, item.destination, "category destination is occupied")
                    continue
                parent = Path(item.destination).parent
                if str(parent) != ".":
                    current = Path()
                    for part in parent.parts:
                        current /= part
                        try:
                            manager.create_directory(current)
                        except OperationError as exc:
                            if not (args.root / current).is_dir():
                                failed.append({"source": item.source, "error": str(exc)})
                                break
                    else:
                        try:
                            manager.move_file(item.source, item.destination)
                            moved += 1
                            done.append({"from": item.source, "to": item.destination})
                        except OperationError as exc:
                            failed.append({"source": item.source, "error": str(exc)})
                else:
                    try:
                        manager.move_file(item.source, item.destination)
                        moved += 1
                        done.append({"from": item.source, "to": item.destination})
                    except OperationError as exc:
                        failed.append({"source": item.source, "error": str(exc)})
            print(json.dumps({"moved": moved, "files": done, "undo": f'ifa undo "{args.root}"', "failed": failed, "skipped": skipped, "manifest": str(manager.manifest)}, ensure_ascii=False, indent=2))
            return 1 if failed else 0
        elif args.command == "rollback":
            operation_id = OperationManager(args.root).rollback(args.operation_id)
            print(operation_id)
        elif args.command == "undo":
            result = OperationManager(args.root).undo_last_batch(skip_failed=args.skip_failed)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 1 if result["failed"] else 0
        elif args.command == "recover":
            print(json.dumps(OperationManager(args.root).recover_pending(), ensure_ascii=False, indent=2))
        elif args.command == "scaffold":
            ids = scaffold(args.template, args.destination, name=args.name)
            print(json.dumps({"created_operations": ids, "manifest": str(args.destination.parent / ".ifa" / "operations.jsonl")}, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, OperationError) as exc:
        print(f"ifa: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
