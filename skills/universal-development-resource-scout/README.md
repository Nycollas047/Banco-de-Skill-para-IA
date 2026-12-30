# Universal Development Resource Scout

UDRS is a Codex skill and small Python discovery library. It turns a focused engineering request into bounded calls to provider APIs, normalizes results, records evidence, and reports compatibility, license, maintenance, and security unknowns separately.

## Implemented providers

| Provider | Search behavior | Credentials |
| --- | --- | --- |
| GitHub | Public repository search and metadata | Not required; unauthenticated API rate limits apply |
| crates.io | Public crate search and metadata | Not required; client identifies itself and avoids parallel requests to this provider |
| npm | Public package search and exact latest-version metadata | Not required |
| PyPI | Exact project-name lookup only | Not required |
| Openverse | Public image search and indexed license details | Not required for ordinary anonymous searches; API limits apply |

OSV batch checks are used for exact npm, PyPI, and crates.io versions. A successful empty OSV response means only that OSV returned no matching advisory for that query. The GitHub adapter does not currently resolve a commit or package coordinate for OSV.

## Run

Requires Python 3.10 or newer. No runtime third-party packages are needed.

```bash
python -m udrs "lightweight Rust image processing library" --format json
python -m udrs "commercial-use game image assets" --providers openverse --limit 5
python -m unittest discover -s tests -v
```

Run the command from this skill directory. The query command only reads provider metadata; it never downloads, installs, or executes a result. Network access is required for live discovery. Provider errors are included in partial reports.

To make this workspace copy available for normal Codex skill discovery, copy or link the folder into `${CODEX_HOME:-$HOME/.codex}/skills/`. This project was created in the current workspace and was not installed into the user's global skill directory.

Use `--context-json` to supply explicit constraints, for example:

```bash
python -m udrs "image assets" --providers openverse \
  --context-json '{"platforms":["Linux","Windows"],"commercial_usage":true}' --format json
```

Use `--skip-security` to omit the bounded OSV batch request. Use `--providers` to limit or override provider routing. Defaults are in `config/default.json`; the ranker weights are in `config/ranking.json`.

Measure local ranking cost on synthetic metadata with `python scripts/benchmark_core.py --resources 1000`. This does not measure provider latency or live network behavior.

## Architecture

- `udrs/context.py`, `planner.py`: conservative context extraction and provider routing.
- `udrs/adapters/`: independent API clients for GitHub, crates.io, npm, PyPI, and Openverse.
- `udrs/http.py`, `cache.py`: HTTPS-only JSON transport with same-host redirects, response bounds, timeout, bounded retry, and in-memory TTL cache.
- `udrs/verification.py`, `ranking.py`: separate source, license, compatibility, maintenance, OSV, and ranking assessments.
- `udrs/orchestrator.py`, `reporting.py`: bounded parallel search, partial-failure handling, JSON and text reports.
- `udrs/acquisition.py`: explicit approval record and a streaming staging downloader. The discovery CLI never calls it.
- `schemas/`, `references/`, `tests/`: machine-readable contracts, provider and verification notes, and offline tests.

## Acquisition boundary

The acquisition helper requires a `DownloadApproval` bound to resource ID, version, exact HTTPS URL, and exact destination under a staging root. It rejects redirects, enforces size and optional SHA-256 constraints, writes to a temporary file and atomically publishes the completed file. It does not unpack archives, install packages, or execute files. The skill must obtain explicit user approval in the conversation before creating that approval record.

## Known limitations

- Candidates mix each provider's relevance order with the most used entries that mention every search word. Usage is not quality, and well-known packages that the provider does not return (for example `date-fns` for "date formatting" on npm) stay out; try other keywords or a higher `--limit`.
- crates.io needs two searches plus one license lookup per result, at one request per second.
- PyPI has exact-name lookup here because its supported JSON interface is not full-text search.
- Openverse currently searches images only; each license remains provider-reported and should be checked at the creator's license page before distribution.
- Search results do not prove official project ownership. Compatibility is not tested by building or running candidate code.
- Dependency metadata is partial and provider-specific; missing dependency data remains unknown.
- Security coverage is OSV-only for exact npm, PyPI, and crates.io versions. No match is not proof of safety.
- The in-memory cache lasts only for the current process. CLI invocations do not share cache state.
- API availability and provider limits can change; failed providers do not invalidate results from other providers.
