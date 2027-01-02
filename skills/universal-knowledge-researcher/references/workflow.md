# Research workflow

1. Understand the problem: who needs the answer, what decision depends on it, constraints (platform, version, date, budget).
2. Decompose into questions that a source could actually answer. One question, one thing.
3. Identify the disciplines. Give each at least one question, or say why it is left out.
4. Select sources per question (`data/sources.json` is the starting point, never the limit).
5. Expand terminology: synonyms, official API names, acronyms, older names, the other language.
6. Research. Choose the strategy that fits the question:

| Strategy | Question it answers |
|---|---|
| Concept | What is it? |
| Mechanism | Why and how does it happen? |
| Dependency | What must exist or be true first? |
| Evidence | Who measured it, and how? |
| Historical | When did it change? |
| Cross-reference | Do independent sources agree? |

7. Follow references to the original publication, standard or source code.
8. Evaluate each source (`evidence.md`).
9. Cross-reference independent evidence.
10. Detect contradictions and outdated information.
11. Find gaps: missing concepts, uninvestigated dependencies, missing evidence, unvalidated assumptions, unexplored disciplines, missing implementation requirements, unresolved contradictions.
12. Research again where a gap would change the conclusion.
13. Synthesize across disciplines: explanation, architecture or implementation options, requirements, alternatives, risks, how to validate.
14. Report.

**Discovering new sources:** look at who the good sources cite; search the official name plus "documentation", "specification", "systematic review" or "standard"; check the project's own repository; try the same query in Portuguese (SciELO, university repositories). Record for each new source its domain, publication type, authority and access. Propose adding recurring ones to the registry; editing the registry needs approval when it is part of the user's project.

**Stop when** the questions are answered with adequate evidence, or new searches only repeat known origins, or the rest requires measurement, paid access or approval. Say which of these happened.

## Registry format

Each entry of `data/sources.json`: `id`, `name`, `url`, `domains`, `type`, `level` (A, B, C or `varies`), `access` (`open`, `mixed`, `unknown`), `check` (`date`, `result`: `ok`, `redirect`, `needs-js`, `captcha`, `blocked`, `error`, `unclear`), `note`. `check` says whether the address answered on that date, nothing about its quality.
