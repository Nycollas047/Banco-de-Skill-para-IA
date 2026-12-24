# Integration guidance

For a selected candidate, point to its official project documentation and registry record. Explain the package coordinate, version selection, platform/runtime constraints, transitive dependencies, and any configuration change supported by that documentation.

Do not modify the user's project during discovery. Do not run package-manager commands, copy artifacts, or execute setup instructions without separate authorization. If the official documentation does not establish an integration detail, state what remains unknown and ask before making a project change that depends on it.

Examples of useful evidence:

- Rust: crate page, docs.rs page, Cargo feature and MSRV declarations.
- npm: package registry record, repository link, package docs, `engines` and dependency metadata.
- PyPI: project metadata, `requires_python`, official repository/docs URLs, and release file hashes if an artifact is later authorized.
- Visual assets: original creator landing page, exact asset license, attribution text, and file format. The Openverse search page alone is not a substitute for those terms.
