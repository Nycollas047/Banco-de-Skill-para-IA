#!/usr/bin/env python3
"""Score which skills a model recommended for each scenario. Reads only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCENARIOS = Path(__file__).resolve().parents[1] / "evaluations" / "scenarios.json"


def blind(data: dict) -> list[dict]:
    """What the model under test may see: requests without the expected answers."""
    return [{"id": case["id"], "request": case["request"]} for case in data["cases"]]


def score(data: dict, answers: dict) -> dict:
    known = set(data["skills"])
    wrong, correct, by_kind = [], 0, {}
    for case in data["cases"]:
        given = answers.get(case["id"])
        kind = by_kind.setdefault(case["kind"], [0, 0])
        kind[1] += 1
        if not isinstance(given, list):
            wrong.append({"id": case["id"], "problem": "no answer"})
            continue
        chosen, expected = set(map(str, given)), set(case["expected"])
        missing = sorted(expected - chosen)
        extra = sorted(chosen - expected - set(case["optional"]))
        if missing or extra:
            wrong.append({"id": case["id"], "missing": missing, "extra": extra,
                          "invented": sorted(chosen - known), "why": case["why"]})
        else:
            correct += 1
            kind[0] += 1
    total = len(data["cases"])
    return {"correct": correct, "total": total,
            "by_kind": {name: f"{hit}/{count}" for name, (hit, count) in by_kind.items()},
            "wrong": wrong}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", nargs="?", type=Path, help='JSON {"c01": ["skill-name"], "c11": []}')
    parser.add_argument("--blind", action="store_true", help="print the requests without the expected answers")
    args = parser.parse_args(argv)
    data = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    if args.blind:
        print(json.dumps(blind(data), ensure_ascii=False, indent=1))
        return 0
    if not args.answers:
        parser.error("give an answers file or --blind")
    try:
        answers = json.loads(args.answers.read_text(encoding="utf-8"))
        if not isinstance(answers, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as exc:
        print(f"error: could not read the answers: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(score(data, answers), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
