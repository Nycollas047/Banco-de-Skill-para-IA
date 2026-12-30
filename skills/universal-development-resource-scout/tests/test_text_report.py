import unittest

from udrs.models import ProviderResult


class TextReportCoverageTests(unittest.TestCase):
    def test_text_report_renders_provider_coverage(self):
        from udrs.context import TaskContextAnalyzer
        from udrs.orchestrator import DiscoveryOrchestrator
        from udrs.planner import ResourceRequirementPlanner
        from udrs.reporting import to_text

        context = TaskContextAnalyzer().analyze("image library")
        requirement = ResourceRequirementPlanner().plan("image library", context)[0]
        requirement.providers = ["fake"]

        class Fake:
            provider = "fake"

            def search(self, *args, **kwargs):
                return ProviderResult(provider="fake", status="ok")

        report = DiscoveryOrchestrator({"fake": Fake()}).discover(
            "image library", context, requirement, limit=1, check_security=False)
        self.assertIn("Provider coverage", to_text(report))


if __name__ == "__main__":
    unittest.main()
