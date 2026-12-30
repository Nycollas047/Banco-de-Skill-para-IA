import unittest

from udrs.cache import BoundedTTLCache
from udrs.context import TaskContextAnalyzer
from udrs.models import Resource
from udrs.planner import ResourceRequirementPlanner
from udrs.verification import VerificationEngine


def sample_resource(**updates):
    fields = dict(id="pypi:sample", name="sample", category="library", description="image processing",
                  provider="pypi", url="https://example.org/sample", registry_url="https://pypi.org/project/sample/",
                  registry_verified=True, language="Python", version="1.0", license_id="MIT",
                  license_status="provider_reported", license_url="https://example.org/sample/license",
                  dependencies=["a", "b"], dependency_count=2)
    fields.update(updates)
    return Resource(**fields)


class ContextTests(unittest.TestCase):
    def test_extracts_only_explicit_constraints(self):
        context = TaskContextAnalyzer().analyze("Rust image library for Linux and Windows with commercial use")
        self.assertEqual(context.languages, ["Rust"])
        self.assertEqual(context.platforms, ["Linux", "Windows"])
        self.assertTrue(context.commercial_usage)
        self.assertEqual(context.resource_type, "development_library")  # "library" wins over "image"

    def test_portuguese_and_negation(self):
        context = TaskContextAnalyzer().analyze("ícones para uso não comercial, para usuarios da community")
        self.assertEqual(context.resource_type, "visual_asset")
        self.assertFalse(context.commercial_usage)
        self.assertEqual((context.platforms, context.frameworks), ([], []))

    def test_keeps_absent_values_unknown(self):
        context = TaskContextAnalyzer().analyze("Find an existing development resource")
        self.assertEqual(context.languages, [])
        self.assertEqual(context.platforms, [])
        self.assertIsNone(context.commercial_usage)
        self.assertIsNone(context.graphics_api)

    def test_planner_routes_by_resource_and_language(self):
        rust = TaskContextAnalyzer().analyze("Rust physics library")
        asset = TaskContextAnalyzer().analyze("commercial game images")
        self.assertEqual(ResourceRequirementPlanner().plan("Rust physics library", rust)[0].providers,
                         ["crates", "github"])
        self.assertEqual(ResourceRequirementPlanner().plan("commercial game images", asset)[0].providers,
                         ["openverse", "github"])


class CacheTests(unittest.TestCase):
    def test_expiry_and_capacity_are_bounded(self):
        now = [10.0]
        cache = BoundedTTLCache(max_entries=2, ttls={"search": 1}, clock=lambda: now[0])
        cache.set("search", "a", 1)
        cache.set("search", "b", 2)
        cache.set("search", "c", 3)
        self.assertEqual(len(cache), 2)
        self.assertIsNone(cache.get("search", "a"))
        now[0] = 12.0
        self.assertIsNone(cache.get("search", "b"))

    def test_oversized_entries_are_not_cached(self):
        cache = BoundedTTLCache(max_total_bytes=128, max_entry_bytes=32)
        cache.set("metadata", "large", "x" * 1000)
        self.assertIsNone(cache.get("metadata", "large"))

    def test_cache_returns_a_copy_to_prevent_mutable_result_reuse(self):
        cache = BoundedTTLCache()
        value = [{"name": "original"}]
        cache.set("search", "key", value)
        value[0]["name"] = "changed"
        from_cache = cache.get("search", "key")
        from_cache[0]["name"] = "caller mutation"
        self.assertEqual(cache.get("search", "key")[0]["name"], "original")


class VerificationTests(unittest.TestCase):
    def test_commercial_asset_noncommercial_license_is_restricted(self):
        resource = sample_resource(category="image_asset", provider="openverse", license_id="CC-BY-NC-SA",
                                   license_status="provider_reported")
        result = VerificationEngine().verify_license(resource, commercial_usage=True)
        self.assertEqual(result["commercial_use"], "restricted")
        self.assertEqual(result["decision"], "incompatible")

    def test_unknown_license_does_not_pass_commercial_gate(self):
        resource = sample_resource(license_id=None, license_status="unknown")
        result = VerificationEngine().verify_license(resource, commercial_usage=True)
        self.assertEqual(result["decision"], "requires_further_verification")

    def test_compatibility_does_not_claim_platform_support_without_evidence(self):
        resource = sample_resource()
        result = VerificationEngine().verify_compatibility(resource, {"languages": ["Python"],
                                                                        "platforms": ["Linux", "Windows"]})
        self.assertEqual(result["language_status"], "verified_compatible")
        self.assertEqual(result["platform_status"], "unknown")
        self.assertEqual(result["status"], "unknown")
        self.assertFalse(result["tested"])

    def test_activity_date_is_not_called_maintained(self):
        resource = sample_resource(last_activity="2026-12-01T00:00:00Z")
        result = VerificationEngine().verify_maintenance(resource)
        self.assertEqual(result["status"], "activity_date_reported")


if __name__ == "__main__":
    unittest.main()
