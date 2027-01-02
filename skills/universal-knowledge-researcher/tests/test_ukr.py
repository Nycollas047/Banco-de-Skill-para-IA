import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ukr  # noqa: E402

DOMAINS = {"game-development", "health-sciences", "engineering", "computer-science", "artificial-intelligence",
           "mathematics", "physics", "chemistry-natural-sciences", "history-general"}


def source(i, **extra):
    base = dict(id=i, title=i, url=f"https://example.org/{i}", publisher="p", published="2026",
                accessed="2027-01-02", level="A", type="official-documentation", read="full")
    return {**base, **extra}


def ledger(sources, stances, **extra):
    base = dict(question="q?", date="2027-01-02", questions=[dict(id="q1", text="t", discipline="d")], sources=sources,
                claims=[dict(id="c1", question="q1", text="x", evidence=[dict(source=s, stance=v) for s, v in stances])])
    return {**base, **extra}


def status(sources, stances):
    return ukr.check(ledger(sources, stances))["claims"]["c1"]["status"]


def test_two_independent_origins_corroborate():
    assert status([source("a"), source("b")], [("a", "supports"), ("b", "supports")]) == "corroborated"


def test_copies_count_once():
    for copy in (dict(derived_from=["a"]), dict(url="http://www.example.org/a/?utm_source=x")):
        assert status([source("a"), source("b", **copy)], [("a", "supports"), ("b", "supports")]) == "single-source"
    same = [source("a", doi="10.1145/3695992"), source("b", doi="10.1145/3695992")]
    assert status(same, [("a", "supports"), ("b", "supports")]) == "single-source"


def test_ai_material_and_snippets_do_not_verify():
    ai = source("a", type="ai-generated-encyclopedia")
    assert status([ai], [("a", "supports")]) == "unverified"
    assert status([source("a", read="snippet")], [("a", "supports")]) == "unverified"
    assert status([ai, source("b", derived_from=["a"])], [("b", "supports")]) == "unverified"


def test_original_beats_the_copy_that_distorts_it():
    sources = [source("a"), source("b", derived_from=["a"])]
    assert status(sources, [("a", "contradicts"), ("b", "supports")]) == "contradicted"


def test_disagreement_is_disputed_and_listed_as_gap():
    result = ukr.check(ledger([source("a"), source("b")], [("a", "supports"), ("b", "contradicts")]))
    assert result["claims"]["c1"]["status"] == "disputed"
    assert any("c1" in gap for gap in result["gaps"])


def test_fabricated_or_missing_evidence_is_an_error():
    assert any("não está no registro" in e for e in ukr.check(ledger([source("a")], [("zz", "supports")]))["errors"])
    assert any("sem evidência" in e for e in ukr.check(ledger([source("a")], []))["errors"])
    assert any("DOI" in e for e in ukr.check(ledger([source("a", doi="abc")], [("a", "supports")]))["errors"])
    assert any("URL" in e for e in ukr.check(ledger([source("a", url="www.x")], [("a", "supports")]))["errors"])
    assert ukr.check(dict(question="q?", sources=[], claims=[]))["errors"]


def test_gaps_old_sources_and_medical_warning():
    data = ledger([source("a", published="2015", level="C")], [("a", "supports")], flags=["medical"],
                  disciplines=["d", "outra"])
    result = ukr.check(data)
    assert any("2015" in w for w in result["warnings"])
    assert any("médica" in w for w in result["warnings"])
    assert any("outra" in g for g in result["gaps"])


def test_score_renormalizes_and_reports_coverage():
    assert ukr.score(source("a", scores=dict(authority=5, evidence=5))) == (100, 45)
    assert ukr.score(source("a", scores=dict(authority=5, recency="n/a")))[1] == 24
    assert ukr.score(source("a")) == (None, 0)
    assert sum(ukr.WEIGHTS.values()) == 100


def test_report_has_twelve_sections_in_both_languages():
    for language, word in (("en", "Executive Summary"), ("pt", "Resumo executivo")):
        data = ledger([source("a")], [("a", "supports")], language=language)
        text = ukr.report(data, ukr.check(data))
        assert sum(line.startswith("## ") for line in text.splitlines()) == 12
        assert word in text and "(https://example.org/a)" in text


def test_registry_is_well_formed():
    data = ukr.load(ROOT / "data" / "sources.json")
    ids = [s["id"] for s in data["sources"]]
    assert len(ids) == len(set(ids))
    assert set(data["domains"]) == DOMAINS
    assert {d for s in data["sources"] for d in s["domains"]} == DOMAINS
    for s in data["sources"]:
        assert s["url"].startswith("https://"), s["id"]
        assert s["level"] in (*ukr.LEVELS, "varies"), s["id"]
        assert s["check"]["result"] in {"ok", "redirect", "needs-js", "captcha", "blocked", "error", "unclear"}
    assert any(s["type"] == "ai-generated-encyclopedia" for s in data["sources"])


def test_example_ledger_and_report_are_in_sync():
    data = ukr.load(ROOT / "evaluations" / "ledger-shader-stutter.json")
    result = ukr.check(data)
    assert not result["errors"]
    saved = (ROOT / "evaluations" / "report-shader-stutter.md").read_text(encoding="utf-8")
    assert saved == ukr.report(data, result)
    ukr.load(ROOT / "templates" / "ledger.json")
