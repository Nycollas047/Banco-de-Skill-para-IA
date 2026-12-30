import unittest

from udrs.context import TaskContextAnalyzer
from udrs.http import ProviderError
from udrs.models import Resource
from udrs.orchestrator import DiscoveryOrchestrator
from udrs.planner import ResourceRequirementPlanner
from udrs.ranking import RankingEngine
from udrs.verification import OSVSecurityVerifier


def resource(**kwargs):
    data = {"id": "npm:demo", "name": "demo", "category": "library", "description": "image tool",
            "provider": "npm", "url": "https://npmjs.com/package/demo", "registry_url": "https://npmjs.com/package/demo",
            "registry_verified": True, "version": "1.0.0", "license_id": "MIT", "license_status": "provider_reported",
            "license_url": "https://npmjs.com/package/demo", "dependency_count": 2}
    data.update(kwargs)
    return Resource(**data)


class FakeAdapter:
    def __init__(self, provider, items=None, error=None):
        self.provider = provider
        self.items = items or []
        self.error = error

    def search(self, query, limit):
        if self.error:
            raise self.error
        return self.items[:limit]


class FakeSecurityHttp:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def request_json(self, provider, url, **kwargs):
        self.calls.append((provider, url, kwargs))
        if self.error:
            raise self.error
        return self.response


class SecurityTests(unittest.TestCase):
    def test_osv_empty_result_is_not_assessed_as_secure(self):
        item = resource()
        http = FakeSecurityHttp({"results": [{}]})
        OSVSecurityVerifier(http).assess_many([item])
        self.assertEqual(item.security_status, "no_known_vulnerability_found_in_osv")
        self.assertIn("not proof", item.assessment["security"]["limitation"])

    def test_osv_failure_remains_not_assessed(self):
        item = resource()
        http = FakeSecurityHttp(error=ProviderError("osv", "network_timeout", "timeout"))
        OSVSecurityVerifier(http).assess_many([item])
        self.assertEqual(item.security_status, "not_assessed")

    def test_osv_advisory_is_reported(self):
        item = resource()
        http = FakeSecurityHttp({"results": [{"vulns": [{"id": "GHSA-test", "summary": "test issue"}]}]})
        OSVSecurityVerifier(http).assess_many([item])
        self.assertEqual(item.security_status, "known_vulnerability_found")
        self.assertEqual(item.vulnerabilities[0]["id"], "GHSA-test")

    def test_security_result_is_cached_by_exact_package_version(self):
        item = resource()
        http = FakeSecurityHttp({"results": [{}]})
        checker = OSVSecurityVerifier(http)
        checker.assess_many([item])
        second = resource()
        checker.assess_many([second])
        self.assertEqual(len(http.calls), 1)
        self.assertTrue(second.assessment["security"]["cached"])


class RankingAndOrchestratorTests(unittest.TestCase):
    def test_unknown_commercial_license_forces_verification(self):
        item = resource(license_id=None, license_status="unknown")
        item.assessment["compatibility"] = {"status": "verified_compatible"}
        item.assessment["source"] = {"official_project_status": "unknown"}
        from udrs.verification import VerificationEngine
        VerificationEngine().verify_license(item, commercial_usage=True)
        recommendation = RankingEngine().rank([item], "demo image tool", {"commercial_usage": True})[0]
        self.assertEqual(recommendation.status, "requires_further_verification")

    def test_known_vulnerability_is_not_recommended(self):
        item = resource()
        item.security_status = "known_vulnerability_found"
        item.assessment["compatibility"] = {"status": "likely_compatible"}
        item.assessment["source"] = {"official_project_status": "unknown"}
        from udrs.verification import VerificationEngine
        VerificationEngine().verify_license(item)
        recommendation = RankingEngine().rank([item], "demo image tool", {})[0]
        self.assertEqual(recommendation.status, "not_recommended")

    def test_provider_failure_does_not_discard_other_provider_results(self):
        ctx = TaskContextAnalyzer().analyze("JavaScript package for Linux")
        requirement = ResourceRequirementPlanner().plan("JavaScript package for Linux", ctx)[0]
        requirement.providers = ["npm", "github"]
        item = resource()
        orch = DiscoveryOrchestrator({
            "npm": FakeAdapter("npm", [item]),
            "github": FakeAdapter("github", error=ProviderError("github", "rate_limited", "limited")),
        })
        report = orch.discover("demo image tool", ctx, requirement, check_security=False)
        self.assertEqual(report.status, "partial")
        self.assertEqual(len(report.resources), 1)
        self.assertEqual({result.status for result in report.provider_results}, {"completed", "rate_limited"})
        self.assertFalse(report.acquisition["completed"])

    def test_ranking_weights_are_configurable_and_normalized(self):
        engine = RankingEngine({"functional_suitability": 2.0, "compatibility": 0.0,
                                "source_reliability": 0.0, "maintenance": 0.0,
                                "security_evidence": 0.0, "license_suitability": 0.0,
                                "resource_efficiency": 0.0, "popularity": 0.0})
        self.assertEqual(engine.weights["functional_suitability"], 1.0)
        self.assertEqual(sum(engine.weights.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
