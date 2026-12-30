#!/usr/bin/env python3
"""Ordena um registro de ideias e mostra o que cada rodada trouxe. Só biblioteca padrão."""
import argparse
import json
import sys
from pathlib import Path

ROLES = ("base", "control", "other")


def validate(data):
    errors = []
    criteria = {c.get("id"): c.get("weight") for c in data.get("criteria", [])}
    if not criteria or any(not isinstance(w, (int, float)) or w <= 0 for w in criteria.values()):
        errors.append("criteria: precisa de ao menos um critério com peso positivo")
    rounds = {}
    for r in data.get("rounds", []):
        if r.get("id") in rounds:
            errors.append(f"rodada repetida: {r.get('id')}")
        rounds[r.get("id")] = r
        if r.get("role") not in ROLES:
            errors.append(f"rodada {r.get('id')}: role deve ser um de {ROLES}")
    if sum(r.get("role") == "base" for r in rounds.values()) != 1:
        errors.append("precisa de exatamente uma rodada base")
    ideas = {}
    for idea in data.get("ideas", []):
        ident = idea.get("id")
        if ident in ideas:
            errors.append(f"ideia repetida: {ident}")
        ideas[ident] = idea
    for ident, idea in ideas.items():
        if idea.get("round") not in rounds:
            errors.append(f"{ident}: rodada desconhecida")
        if not str(idea.get("text", "")).strip():
            errors.append(f"{ident}: sem texto")
        target = idea.get("duplicate_of")
        if target is not None:
            if target == ident or target not in ideas or ideas[target].get("duplicate_of") is not None:
                errors.append(f"{ident}: duplicate_of deve apontar para uma ideia original")
            continue
        scores = idea.get("scores", {})
        if set(scores) != set(criteria) or any(not isinstance(v, int) or not 1 <= v <= 5 for v in scores.values()):
            errors.append(f"{ident}: precisa de uma nota inteira de 1 a 5 em cada critério")
    return errors


def report(data, top=3):
    weights = {c["id"]: c["weight"] for c in data["criteria"]}
    groups = {}
    for idea in data["ideas"]:
        key = idea.get("duplicate_of") or idea["id"]
        groups.setdefault(key, set()).add(idea["round"])
    ranked = []
    for idea in data["ideas"]:
        if idea.get("duplicate_of") is None:
            score = sum(idea["scores"][c] * w for c, w in weights.items()) / sum(weights.values())
            ranked.append(dict(id=idea["id"], score=round(score, 2), rounds=sorted(groups[idea["id"]]),
                               text=idea["text"]))
    ranked.sort(key=lambda item: -item["score"])
    # Empate na linha de corte entra inteiro: a ordem de escrita não decide.
    cutoff = ranked[min(top, len(ranked)) - 1]["score"] if ranked else 0
    selected = [item for item in ranked if item["score"] >= cutoff]
    per_round = {}
    for r in data["rounds"]:
        ident = r["id"]
        exclusive = [key for key, found in groups.items() if found == {ident}]
        per_round[ident] = dict(
            role=r["role"],
            proposed=sum(idea["round"] == ident for idea in data["ideas"]),
            exclusive=len(exclusive),
            exclusive_selected=sum(item["id"] in exclusive for item in selected),
        )
    return dict(unique_ideas=len(ranked), selected=selected, rounds=per_round)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=("validate", "report"))
    parser.add_argument("file")
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args(argv)
    if args.top < 1:
        parser.error("--top precisa ser 1 ou mais")
    data = json.loads(Path(args.file).read_text(encoding="utf-8-sig"))
    errors = validate(data)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    if args.cmd == "report":
        print(json.dumps(report(data, args.top), ensure_ascii=False, indent=2))
    else:
        print(f"ok: {len(data['ideas'])} ideias em {len(data['rounds'])} rodadas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
