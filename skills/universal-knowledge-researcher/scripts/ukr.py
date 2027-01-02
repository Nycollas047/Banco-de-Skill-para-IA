#!/usr/bin/env python3
"""Catálogo de fontes e registro de pesquisa do UKR. Só usa a biblioteca padrão e não acessa a rede.

  python ukr.py sources [--domain game-development] [--type specialized-wiki]
  python ukr.py check registro.json [--stale-years 5]
  python ukr.py report registro.json > relatorio.md
"""
import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

REGISTRY = Path(__file__).resolve().parent.parent / "data" / "sources.json"
WEIGHTS = {"authority": 20, "evidence": 25, "editorial": 15, "recency": 15, "independence": 10, "reproducibility": 15}
LEVELS = ("A", "B", "C")
READ = ("full", "partial", "snippet")
CLAIM_TYPES = ("fact", "hypothesis", "proposal")
AI_TYPES = ("ai-generated-encyclopedia", "ai-generated")
DOI = re.compile(r"10\.\d{4,9}/\S+")
URL_DOI = re.compile(r"(?:doi\.org/|/doi/(?:abs/|full/|pdf/|epdf/)?)(10\.\d{4,9}/[^?#]+)", re.I)
URL_ARXIV = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([a-z.-]*/?\d{4}\.?\d{3,5})(?:v\d+)?", re.I)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def normalize_url(url):
    parts = urlsplit(url.strip())
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")])
    host = parts.netloc.lower().removeprefix("www.")
    return urlunsplit(("https", host, parts.path.rstrip("/"), query, ""))


def publication_keys(source):
    """Tudo o que identifica a publicação, mesmo publicada em endereços diferentes."""
    url = source.get("url") or ""
    keys = [("url", normalize_url(url))]
    doi, arxiv = URL_DOI.search(url), URL_ARXIV.search(url)
    for found in (source.get("doi"), doi and doi[1]):
        if found:
            keys.append(("doi", found.lower().rstrip("/").removesuffix(".pdf")))
    if arxiv:
        keys.append(("arxiv", arxiv[1].lower()))
    if source.get("origin"):
        keys.append(("origin", source["origin"]))
    return keys


def score(source):
    """(nota 0-100, cobertura 0-100). Critério sem nota não conta como zero nem como cheio."""
    values = source.get("scores") or {}
    applicable = {k: w for k, w in WEIGHTS.items() if values.get(k) != "n/a"}
    rated = {k: w for k, w in applicable.items() if isinstance(values.get(k), (int, float))}
    if not rated:
        return None, 0
    total = sum(values[k] / 5 * w for k, w in rated.items()) / sum(rated.values()) * 100
    return round(total), round(sum(rated.values()) / sum(applicable.values()) * 100)


def groups(sources):
    """Junta cópias da mesma publicação (DOI, URL, origin ou derived_from): id da fonte -> grupo."""
    parent = {s["id"]: s["id"] for s in sources}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen = {}
    for s in sources:
        for key in publication_keys(s):
            if key in seen:
                parent[find(s["id"])] = find(seen[key])
            seen.setdefault(key, s["id"])
        for other in s.get("derived_from") or []:
            if other in parent:
                parent[find(s["id"])] = find(other)
    return {i: find(i) for i in parent}


def from_ai(source, by_id, seen=()):
    """IA, ou quem só repassa IA: nenhum dos dois verifica coisa alguma."""
    if source.get("type") in AI_TYPES:
        return True
    parents = [by_id[o] for o in source.get("derived_from") or [] if o in by_id and o not in seen]
    return bool(parents) and all(from_ai(o, by_id, (*seen, source["id"])) for o in parents)


def claim_status(claim, by_id, group):
    """Estado calculado a partir das fontes independentes; nunca é declarado à mão."""
    if claim.get("type", "fact") != "fact":
        return dict(status=claim["type"], supporting=0, contradicting=0)
    per_group = {}
    for item in claim.get("evidence", []):
        source = by_id.get(item.get("source"))
        if source:
            per_group.setdefault(group[source["id"]], []).append((source, item.get("stance")))
    supporting = contradicting = 0
    backers = []
    for items in per_group.values():
        # quem só repassa não vence o original: se o original se pronuncia, vale o original
        originals = [x for x in items if not x[0].get("derived_from")]
        usable = [(s, stance) for s, stance in (originals or items)
                  if not from_ai(s, by_id) and s.get("read") != "snippet"]
        supports = [s for s, stance in usable if stance == "supports"]
        supporting += bool(supports)
        if supports:
            backers.append(supports)
        contradicting += any(stance == "contradicts" for _, stance in usable)
    if supporting and contradicting:
        status = "disputed"
    elif contradicting:
        status = "contradicted"
    else:
        status = ("unverified", "single-source", "corroborated")[min(supporting, 2)]
    return dict(status=status, supporting=supporting, contradicting=contradicting,
                by=[[s["id"] for s in group_] for group_ in backers])


def shared_authors(status, by_id):
    """Publicações diferentes da mesma equipe confirmam menos do que parece."""
    found = []
    for ident, value in status.items():
        teams = [{" ".join(a.replace(".", " ").split()).casefold() for i in ids for a in by_id[i].get("authors") or []}
                 for ids in value.get("by", [])]
        common = {a for n, team in enumerate(teams) for other in teams[n + 1:] for a in team & other}
        if common:
            found.append(dict(claim=ident, authors=sorted(common)))
    return found


def shape_errors(ledger):
    """Um registro preenchido por um modelo pode vir com o tipo errado: dizer onde, sem quebrar."""
    if not isinstance(ledger, dict):
        return ["o registro deve ser um objeto JSON"]
    errors = []
    for key in ("questions", "sources", "claims"):
        value = ledger.get(key, [])
        if not isinstance(value, list) or not all(isinstance(x, dict) for x in value):
            errors.append(f"{key} deve ser uma lista de objetos")
    for key in ("constraints", "disciplines", "queries", "limitations", "recommendations", "gaps", "flags"):
        if not isinstance(ledger.get(key, []), list):
            errors.append(f"{key} deve ser uma lista")
    if errors:
        return errors
    for s in ledger.get("sources", []):
        if not isinstance(s.get("scores") or {}, dict):
            errors.append(f"{s.get('id')}: scores deve ser um objeto")
        for key in ("derived_from", "authors"):
            if not isinstance(s.get(key) or [], list):
                errors.append(f"{s.get('id')}: {key} deve ser uma lista")
        for key in ("url", "doi", "origin"):
            if not isinstance(s.get(key) or "", str):
                errors.append(f"{s.get('id')}: {key} deve ser texto")
    for c in ledger.get("claims", []):
        evidence = c.get("evidence") or []
        if not isinstance(evidence, list) or not all(isinstance(x, dict) for x in evidence):
            errors.append(f"{c.get('id')}: evidence deve ser uma lista de objetos")
    return errors


def check(ledger, stale_years=5):
    warnings, gaps = [], []
    errors = shape_errors(ledger)
    if errors:
        return dict(errors=errors, warnings=warnings, gaps=gaps, claims={}, scores={}, duplicates=[], shared=[], weak_medical=[])
    sources = ledger.get("sources", [])
    claims = ledger.get("claims", [])
    questions = ledger.get("questions", [])
    for kind, items in (("fonte", sources), ("afirmação", claims), ("pergunta", questions)):
        ids = [x.get("id") for x in items]
        if None in ids or len(ids) != len(set(ids)):
            errors.append(f"{kind}: id ausente ou repetido")
    if errors:
        return dict(errors=errors, warnings=warnings, gaps=gaps, claims={}, scores={}, duplicates=[], shared=[], weak_medical=[])
    if not str(ledger.get("question") or "").strip():
        errors.append("falta a pergunta da pesquisa")
    if not questions:
        errors.append("falta decompor o problema em perguntas (questions)")
    for kind, items, key in (("fonte", sources, "title"), ("afirmação", claims, "text"), ("pergunta", questions, "text")):
        errors += [f"{x['id']}: {kind} sem {key}" for x in items if not str(x.get(key) or "").strip()]
    by_id = {s["id"]: s for s in sources}
    question_ids = {q["id"] for q in questions}
    year = str(ledger.get("date", ""))[:4]
    for s in sources:
        ident = s["id"]
        parts = urlsplit(s.get("url") or "")
        if parts.scheme not in ("http", "https") or not parts.netloc:
            errors.append(f"{ident}: URL inválida")
        if s.get("level") not in LEVELS:
            errors.append(f"{ident}: level deve ser A, B ou C")
        if s.get("read") not in READ:
            errors.append(f"{ident}: read deve ser um de {READ}")
        if s.get("doi") and not DOI.fullmatch(s["doi"]):
            errors.append(f"{ident}: DOI com formato inválido")
        if not s.get("accessed"):
            errors.append(f"{ident}: falta a data de acesso")
        errors += [f"{ident}: derived_from cita fonte desconhecida: {o}" for o in s.get("derived_from") or [] if o not in by_id]
        for key, value in (s.get("scores") or {}).items():
            if key not in WEIGHTS or not (value is None or value == "n/a" or (isinstance(value, (int, float)) and 0 <= value <= 5)):
                errors.append(f"{ident}: nota inválida em {key} (0 a 5, null ou n/a)")
        published = str(s.get("published") or "")[:4]
        if not published:
            warnings.append(f"{ident}: sem data de publicação")
        elif (s.get("scores") or {}).get("recency") != "n/a" and published.isdigit() and year.isdigit() \
                and int(year) - int(published) > stale_years:
            warnings.append(f"{ident}: publicada em {published}; confirme se ainda vale")
    used = set()
    for c in claims:
        ident = c["id"]
        if c.get("type", "fact") not in CLAIM_TYPES:
            errors.append(f"{ident}: type deve ser um de {CLAIM_TYPES}")
        if c.get("question") not in question_ids:
            errors.append(f"{ident}: pergunta desconhecida")
        if c.get("type", "fact") == "fact" and not c.get("evidence"):
            errors.append(f"{ident}: fato sem evidência; marque como hypothesis ou pesquise")
        for item in c.get("evidence", []):
            if item.get("source") not in by_id:
                errors.append(f"{ident}: cita fonte que não está no registro: {item.get('source')}")
            if item.get("stance") not in ("supports", "contradicts"):
                errors.append(f"{ident}: stance deve ser supports ou contradicts")
            used.add(item.get("source"))
    if errors:
        return dict(errors=errors, warnings=warnings, gaps=gaps, claims={}, scores={}, duplicates=[], shared=[], weak_medical=[])
    group = groups(sources)
    status = {c["id"]: claim_status(c, by_id, group) for c in claims}
    shared = shared_authors(status, by_id)
    warnings += [f"{x['claim']}: fontes de apoio com autores em comum ({len(x['authors'])})" for x in shared]
    warnings += [f"{i}: fonte consultada e não usada em nenhuma afirmação" for i in by_id if i not in used]
    weak = []
    if "medical" in ledger.get("flags", []):
        for c in claims:
            levels = {by_id[e["source"]]["level"] for e in c.get("evidence", []) if e["stance"] == "supports"}
            if c.get("type", "fact") == "fact" and levels and levels <= {"C"}:
                weak.append(c["id"])
                warnings.append(f"{c['id']}: afirmação médica só com fontes nível C; não apresente como recomendação")
    for q in questions:
        facts = [status[c["id"]]["status"] for c in claims if c["question"] == q["id"] and c.get("type", "fact") == "fact"]
        if not facts or set(facts) <= {"unverified"}:
            gaps.append(f"{q['id']}: sem resposta verificada — {q['text']}")
    gaps += [f"{c['id']}: contradição não resolvida" for c in claims if status[c["id"]]["status"] == "disputed"]
    covered = {q.get("discipline") for q in questions}
    gaps += [f"disciplina sem pergunta: {d}" for d in ledger.get("disciplines", []) if d not in covered]
    members = {}
    for ident, root in group.items():
        members.setdefault(root, []).append(ident)
    return dict(errors=errors, warnings=warnings, gaps=gaps + list(ledger.get("gaps", [])), claims=status, shared=shared, weak_medical=weak,
                scores={s["id"]: score(s) for s in sources},
                duplicates=[sorted(m) for m in members.values() if len(m) > 1])


TEXT = {
    "en": dict(
        title="Research report", none="not provided", heads=[
            "Executive Summary", "Problem Definition", "Research Methodology", "Sources Consulted", "Technical Findings",
            "Evidence Assessment", "Cross-Domain Analysis", "Contradictions and Limitations", "Knowledge Gaps",
            "Technical Recommendations", "Validation Strategy", "References"],
        table="| id | Source | Published | Level | Read | Score (coverage) |", note="Scores only order reading priority.",
        dup="Counted as one publication", team="supporting sources share authors, so they are less independent",
        weak="medical claim backed only by level C sources; not a recommendation", proposals="Proposals, not established facts:", accessed="accessed",
        status={}),
    "pt": dict(
        title="Relatório de pesquisa", none="não informado", heads=[
            "Resumo executivo", "Definição do problema", "Método de pesquisa", "Fontes consultadas", "Achados técnicos",
            "Avaliação das evidências", "Análise entre áreas", "Contradições e limitações", "Lacunas de conhecimento",
            "Recomendações técnicas", "Como validar", "Referências"],
        table="| id | Fonte | Publicação | Nível | Leitura | Nota (cobertura) |", note="As notas só ordenam a prioridade de leitura.",
        dup="Contadas como uma só publicação", team="as fontes de apoio têm autores em comum, então são menos independentes",
        weak="afirmação médica apoiada só em fonte de nível C; não vale como recomendação", proposals="São propostas, não fatos estabelecidos:", accessed="acesso em",
        status={"corroborated": "confirmado por fontes independentes", "single-source": "uma fonte",
                "unverified": "não verificado", "disputed": "há divergência", "contradicted": "contrariado",
                "hypothesis": "hipótese", "proposal": "proposta"}),
}


def report(ledger, result):
    t = TEXT.get(ledger.get("language"), TEXT["en"])
    none = t["none"]
    sources = {s["id"]: s for s in ledger.get("sources", [])}
    out = [f"# {t['title']}", "", ledger["question"], ""]

    def head(n):
        out.extend([f"## {n}. {t['heads'][n - 1]}", ""])

    def items(values):
        out.extend([f"- {v}" for v in values] or [none])
        out.append("")

    def para(key):
        out.extend([ledger.get(key) or none, ""])

    def cite(i):
        return f"[{i}]({sources[i]['url']})"

    head(1); para("summary")
    head(2); items([f"{q['id']}: {q['text']} ({q.get('discipline') or none})" for q in ledger["questions"]] + ledger.get("constraints", []))
    head(3); para("methodology"); items([f"`{q}`" for q in ledger.get("queries", [])])
    head(4)
    out.extend([t["table"], "|---|---|---|---|---|---|"])
    for i, s in sources.items():
        value, coverage = result["scores"][i]
        grade = none if value is None else f"{value} ({coverage}%)"
        out.append(f"| {cite(i)} | {s['title'].replace('|', '/')} — {s.get('publisher') or none} | {s.get('published') or none} | {s['level']} | {s['read']} | {grade} |")
    out.extend(["", t["note"], ""])
    head(5)
    for q in ledger["questions"]:
        out.extend([f"### {q['text']}", ""])
        for c in ledger.get("claims", []):
            if c["question"] != q["id"]:
                continue
            state = result["claims"][c["id"]]["status"]
            refs = " ".join(cite(e["source"]) + ("" if e["stance"] == "supports" else " ✗") for e in c.get("evidence", []))
            out.append(f"- **{c['id']}** ({t['status'].get(state, state)}): {c['text']} {refs}".rstrip())
        out.append("")
    head(6)
    counts = {}
    for value in result["claims"].values():
        name = t["status"].get(value["status"], value["status"])
        counts[name] = counts.get(name, 0) + 1
    items([f"{name}: {n}" for name, n in counts.items()] + [f"{t['dup']}: {', '.join(m)}" for m in result["duplicates"]]
          + [f"{x['claim']}: {t['team']} ({', '.join(a.title() for a in x['authors'])})" for x in result["shared"]]
          + [f"{i}: {t['weak']}" for i in result["weak_medical"]])
    head(7); para("cross_domain")
    head(8)
    items([f"{c['id']}: {c['text']}" for c in ledger.get("claims", []) if result["claims"][c["id"]]["status"] in ("disputed", "contradicted")]
          + ledger.get("limitations", []))
    head(9); items(result["gaps"])
    head(10)
    out.extend([t["proposals"], ""]); items(ledger.get("recommendations", []))
    head(11); para("validation")
    head(12)
    for i, s in sources.items():
        who = ", ".join(s.get("authors") or []) or s.get("publisher") or none
        doi = f" DOI {s['doi']}." if s.get("doi") else ""
        note = f" {s['note']}" if s.get("note") else ""
        out.append(f"- **{i}** {who}. *{s['title']}*. {s.get('publisher') or none}, {s.get('published') or none}.{doi} <{s['url']}> ({t['accessed']} {s['accessed']}).{note}")
    return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sources")
    p.add_argument("--domain")
    p.add_argument("--type")
    for name in ("check", "report"):
        p = sub.add_parser(name)
        p.add_argument("ledger")
        p.add_argument("--stale-years", type=int, default=5)
        p.add_argument("--out", help="grava em arquivo UTF-8 (no PowerShell antigo, prefira isto a '>')")
    args = parser.parse_args(argv)
    # o console e o '>' do Windows usam cp1252, que não tem os símbolos do relatório
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if args.cmd == "sources":
        found = [s for s in load(REGISTRY)["sources"]
                 if (not args.domain or args.domain in s["domains"]) and (not args.type or args.type == s["type"])]
        for s in found:
            print(f"{s['id']:26} {s['level']:6} {s['check']['result']:9} {s['url']}  {s['note']}".rstrip())
            if s.get("fallback"):
                print(f"{'':26} alternativa: {s['fallback']}")
        if not found:
            print("Nada no catálogo. Pesquise fontes novas: o catálogo é só o ponto de partida.")
        return 0
    try:
        ledger = load(args.ledger)
    except (OSError, ValueError) as error:
        print(f"Não foi possível ler o registro: {error}", file=sys.stderr)
        return 2
    result = check(ledger, args.stale_years)
    if args.cmd == "report" and result["errors"]:
        print("Corrija antes de gerar o relatório:\n- " + "\n- ".join(result["errors"]), file=sys.stderr)
        return 1
    text = report(ledger, result) if args.cmd == "report" else json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
