# Provider notes

The adapters use structured HTTPS APIs and bounded JSON responses. Search output is discovery data. Confirm high-impact claims in the linked primary documentation or source before making an integration decision.

## GitHub

- Search: `GET https://api.github.com/search/repositories?q=...&per_page=...`
- Metadata: `GET /repos/{owner}/{repo}`
- Releases: `GET /repos/{owner}/{repo}/releases`
- Public search can run without credentials, subject to GitHub's rate limits. HTTP 403 is classified as rate-limited only when the rate-limit header says no quota remains.
- The adapter does not identify whether a repository is the official project; names, owners, and search rank are not proof.

## crates.io

- Search and compact metadata use the crates.io REST API.
- The client sends a User-Agent and keeps crates.io requests sequential in normal orchestration. crates.io's current REST data-access policy documents a maximum of one request per second. The sparse index can be used for other Cargo workflows, but this adapter uses the REST search endpoint.
- Metadata fields such as license and update time are registry-reported, not a legal or maintenance audit.

## npm

- Search: `GET https://registry.npmjs.org/-/v1/search?text=...&size=...`
- Current release metadata: `GET https://registry.npmjs.org/{package}/latest`; scoped names are percent-encoded.
- Exact version details may expose dependencies and engines. Full version history can be much larger and is not requested during ordinary search.

## PyPI

- Exact project metadata: `GET https://pypi.org/pypi/{project}/json`.
- This adapter intentionally returns `unsupported_query` for a natural-language phrase. It does not scrape the HTML search page or present an exact lookup as text search.
- PyPI metadata is supplied by project publishers. Its JSON docs state that uploaded metadata may not match the artifact contents. Do not treat `license` or `requires_python` as independently verified.

## Openverse

- Image search: `GET https://api.openverse.org/v1/images/?q=...&page_size=...`.
- Anonymous public requests are supported, with pagination and rate limits. Optional bearer credentials can be added later without changing the adapter interface.
- Preserve creator, original landing URL, license identifier, version, and license URL when present. The indexed license is a lead; inspect the creator's actual terms before commercial distribution.

## OSV

- Exact package-version checks use one bounded `POST https://api.osv.dev/v1/querybatch` for supported package ecosystems.
- A failed request is `not_assessed`; an empty result is `no_known_vulnerability_found_in_osv`. Neither means the package is secure.

## Primary references

- [GitHub REST search and rate limits](https://docs.github.com/en/rest/search/search) and [REST rate limits](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api)
- [crates.io data access policy](https://crates.io/data-access)
- [npm registry API documentation](https://api-docs.npmjs.com/)
- [PyPI JSON API](https://docs.pypi.org/api/json/)
- [Openverse API](https://api.openverse.org/v1/)
- [OSV API](https://osv.dev/docs/)
