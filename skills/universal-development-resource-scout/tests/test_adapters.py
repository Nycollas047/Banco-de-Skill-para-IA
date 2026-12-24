import unittest

from udrs.adapters.crates import CratesAdapter
from udrs.adapters.github import GitHubAdapter
from udrs.adapters.npm import NpmAdapter
from udrs.adapters.openverse import OpenverseAdapter
from udrs.adapters.pypi import PyPIAdapter
from udrs.cache import BoundedTTLCache
from udrs.http import ProviderError


class FakeHttp:
    user_agent = "test/1"

    def __init__(self, response):
        self.response = response
        self.calls = []

    def request_json(self, provider, url, **kwargs):
        self.calls.append((provider, url, kwargs))
        response = self.response
        if isinstance(response, Exception):
            raise response
        return response


class AdapterTests(unittest.TestCase):
    def test_github_normalizes_search_metadata_without_claiming_official_ownership(self):
        http = FakeHttp({"items": [{"full_name": "acme/widget", "html_url": "https://github.com/acme/widget",
                                    "description": "widget", "language": "Rust", "archived": False,
                                    "pushed_at": "2026-10-01T00:00:00Z", "license": {"spdx_id": "MIT"}}]})
        resource = GitHubAdapter(http).search("widget")[0]
        self.assertEqual(resource.id, "github:acme/widget")
        self.assertEqual(resource.license_id, "MIT")
        self.assertEqual(resource.official_project_status, "unknown")
        self.assertEqual(resource.license_status, "provider_reported")

    def test_crates_search_accepts_null_optional_fields(self):
        http = FakeHttp({"crates": [{"id": "small-crate", "description": "small", "license": None,
                                     "max_version": "1.2.0", "updated_at": "2025-01-01T00:00:00Z",
                                     "keywords": None}]})
        resource = CratesAdapter(http).search("small")[0]
        self.assertEqual(resource.version, "1.2.0")
        self.assertIsNone(resource.license_id)
        self.assertIsNone(resource.provider_reported["keywords"])

    def test_npm_uses_search_result_package_and_publisher_links(self):
        http = FakeHttp({"objects": [{"package": {"name": "image-kit", "version": "2.1.0",
                                                   "description": "image processing", "date": "2026-06-01",
                                                   "links": {"repository": "https://github.com/acme/image-kit.git"}}}]})
        resource = NpmAdapter(http).search("image processing")[0]
        self.assertEqual(resource.version, "2.1.0")
        self.assertEqual(resource.url, "https://github.com/acme/image-kit")
        self.assertIsNone(resource.license_id)

    def test_pypi_refuses_to_present_phrase_as_supported_text_search(self):
        adapter = PyPIAdapter(FakeHttp({}))
        with self.assertRaises(ProviderError) as caught:
            adapter.search("python image processing library")
        self.assertEqual(caught.exception.status, "unsupported_query")

    def test_pypi_exact_lookup_reads_current_info_without_claiming_artifact_verification(self):
        http = FakeHttp({"info": {"name": "sampleproject", "version": "4.0.0", "summary": "sample",
                                  "license_expression": "MIT", "requires_python": ">=3.9",
                                  "requires_dist": ["dependency>=1"], "project_urls": {"Documentation": "https://docs.example.org"}},
                       "urls": [{"size": 123, "upload_time_iso_8601": "2026-01-01T00:00:00Z"}]})
        resource = PyPIAdapter(http).search("sampleproject")[0]
        self.assertEqual(resource.version, "4.0.0")
        self.assertEqual(resource.dependency_count, 1)
        self.assertEqual(resource.license_status, "provider_reported")
        self.assertEqual(resource.provider_reported["latest_file_size"], 123)

    def test_openverse_maps_asset_level_license_and_attribution(self):
        http = FakeHttp({"results": [{"id": "abc", "title": "Open image", "url": "https://media.example.org/a.jpg",
                                      "foreign_landing_url": "https://creator.example.org/a",
                                      "license": "by-sa", "license_version": "4.0",
                                      "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                                      "creator": "Creator", "filetype": "jpg", "filesize": 1234}]})
        resource = OpenverseAdapter(http).search("open image")[0]
        self.assertEqual(resource.url, "https://creator.example.org/a")
        self.assertEqual(resource.license_id, "CC-BY-SA")
        self.assertEqual(resource.provider_reported["creator"], "Creator")
        self.assertEqual(resource.file_size, 1234)

    def test_shared_cache_is_scoped_by_provider(self):
        cache = BoundedTTLCache()
        github_http = FakeHttp({"items": [{"full_name": "org/tool", "html_url": "https://github.com/org/tool"}]})
        npm_http = FakeHttp({"objects": [{"package": {"name": "org-tool", "version": "1.0"}}]})
        github = GitHubAdapter(github_http, cache)
        npm = NpmAdapter(npm_http, cache)
        self.assertEqual(github.search("tool")[0].provider, "github")
        self.assertEqual(npm.search("tool")[0].provider, "npm")
        self.assertEqual(len(github_http.calls), 1)
        self.assertEqual(len(npm_http.calls), 1)

    def test_repeating_identical_search_uses_cache(self):
        http = FakeHttp({"objects": [{"package": {"name": "cached-tool", "version": "1.0"}}]})
        adapter = NpmAdapter(http, BoundedTTLCache())
        first = adapter.search("cached tool")
        second = adapter.search("cached tool")
        self.assertEqual(first[0].id, second[0].id)
        self.assertEqual(len(http.calls), 1)


if __name__ == "__main__":
    unittest.main()
