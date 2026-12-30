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
from .organizer import plan_organization, plan_renames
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


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "environment":
            print(json.dumps(inspect_environment(args.root), ensure_ascii=False, indent=2))
        elif args.command == "scan":
            print(json.dumps([item.to_dict() for item in scan_files(args.root, include_hidden=args.include_hidden)], ensure_ascii=False, indent=2))
        elif args.command == "plan":
            print(json.dumps([item.to_dict() for item in plan_organization(args.root, include_hidden=args.include_hidden, recursive=args.recursive)], ensure_ascii=False, indent=2))
        elif args.command == "rename":
            plan = plan_renames(args.root, include_hidden=args.include_hidden, recursive=args.recursive)
            if not args.apply:
                print(json.dumps([item.to_dict() for item in plan], ensure_ascii=False, indent=2))
                return 0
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
                plan = plan_organization(args.root, include_hidden=args.include_hidden, recursive=args.recursive)
                print(json.dumps([item.to_dict() for item in plan], ensure_ascii=False, indent=2))
                return 0
            manager = OperationManager(args.root)
            manager.batch_id = f"run-{uuid.uuid4().hex}"
            plan = plan_organization(args.root, include_hidden=args.include_hidden, recursive=args.recursive)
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
