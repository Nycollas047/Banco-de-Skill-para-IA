import unittest

from udrs.adapters.base import blend_popular, most_used
from udrs.adapters.crates import CratesAdapter
from udrs.http import ProviderError
from udrs.models import Resource
from udrs.ranking import RankingEngine


class PopularityTests(unittest.TestCase):
    def test_popular_match_is_kept_and_unrelated_popular_item_is_not_promoted(self):
        items = [("a", 5, "image tool"), ("b", 7, "image kit"), ("cli", 10_000, "command line"), ("image", 9000, "imaging")]
        popular = most_used(items, "image language:rust", lambda i: i[1], lambda i: (i[0], i[2]))
        chosen = blend_popular(items, popular, 2, lambda i: i[0])
        self.assertEqual([i[0] for i in chosen], ["a", "image"])

    def test_crates_adds_widely_used_matches_and_survives_their_failure(self):
        class Http:
            user_agent = "test/1"
            fail = False

            def request_json(self, provider, url, **kwargs):
                if not url.endswith("/crates"):
                    return {}
                if kwargs["params"].get("sort") != "recent-downloads":
                    return {"crates": [{"id": "http-x", "recent_downloads": 1}, {"id": "http-y", "recent_downloads": 2}]}
                if self.fail:
                    raise ProviderError("crates.io", "rate_limited", "slow down")
                return {"crates": [{"id": "reqwest", "description": "HTTP client", "recent_downloads": 9000}]}

        http = Http()
        for fail, expected in ((False, ["http-x", "reqwest"]), (True, ["http-x", "http-y"])):
            http.fail = fail
            adapter = CratesAdapter(http)
            adapter.minimum_request_interval = 0
            self.assertEqual([r.name for r in adapter.search("http", limit=2)], expected)

    def test_usage_breaks_a_tie_and_is_explained(self):
        def make(name, downloads):
            return Resource(id=name, name=name, category="library", description="image processing",
                            provider="crates.io", url="https://example.org", registry_url="https://example.org",
                            registry_verified=True, provider_reported={"downloads": downloads})

        ranked = RankingEngine().rank([make("small", 100), make("big", 50_000_000)], "image processing", {})
        self.assertEqual(ranked[0].resource_id, "big")
        self.assertIn("not proof of quality", " ".join(ranked[0].reasons))


if __name__ == "__main__":
    unittest.main()
