# Evaluating evidence

## Level = type of source, not guarantee of truth

| Level | Types |
|---|---|
| A | Primary research, official technical documentation, standards, institutional datasets, original experiments |
| B | Systematic reviews, academic books, specialized encyclopedias, well-referenced technical publications |
| C | Collaborative wikis, community discussion, blogs, tutorials, informal material |

Also record the kind: `primary-research`, `systematic-review`, `official-documentation`, `standard`, `dataset`, `collaborative-wiki`, `specialized-wiki`, `expert-opinion`, `ai-generated-encyclopedia`, `ai-generated`, `news`, `blog`, `community`.

Which level leads depends on the domain: a systematic review outranks one study on whether a treatment works; the official specification outranks any paper on what an API requires; the primary document leads in history, read with historiography.

## Score (priority for reading, not certification)

Rate 0–5, `null` if unknown, `"n/a"` if the criterion does not apply.

| Key | Weight | 5 means | 1 means |
|---|---|---|---|
| authority | 20 | responsible body or recognized expert, identified | anonymous |
| evidence | 25 | data or specification shown, references traceable | bare assertion |
| editorial | 15 | peer or formal editorial review | none visible |
| recency | 15 | current for the version or field | superseded |
| independence | 10 | no interest in the conclusion | sells or promotes it |
| reproducibility | 15 | method or code lets others repeat it | cannot be checked |

Weigh author qualifications inside `authority` and bibliographic transparency inside `evidence`. The tool renormalizes over rated criteria and shows coverage.

## Claim status (computed, never typed)

| Status | Condition |
|---|---|
| corroborated | 2 or more independent origins support it |
| single-source | 1 origin |
| unverified | only AI-generated material (or copies of it) or snippets |
| disputed | independent sources on both sides |
| contradicted | only against |

Independence: same DOI or arXiv id (also when written inside the URL), same URL, same `origin` or `derived_from` collapse into one. When the original and a copy disagree, the original's stance counts. The tool cannot see undeclared copying: look for identical wording, identical numbers and shared references, and declare it.

**Read depth.** `full`: the whole document. `partial`: passages of the document itself that include both what was found and how. `snippet`: a short preview, or a conclusion without its method.

**Same team.** Fill `authors` as "Name Surname", spelled the same way across sources: the tool warns when confirming publications share authors. Expert consensus is opinion, not new data.

**Hedges.** Copy the strength of the original ("might" is not "has been shown"). Check the abstract and the body: they can differ. Before saying a secondary source distorted something, read the passage it relies on.

Consensus is more than a count: look for a review, a standard or several independent groups before calling something settled.

## Contradictions

Check, in order: different version, platform or date; different definition; copy error; real disagreement. Report both sides and what would decide it.

## Numbers

Keep unit, conditions and hardware. A number without method or reference is not evidence. Distinguish a measurement from an opinion survey.
