import unittest

from udrs.adapters.crates import CratesAdapter
from udrs.query import keywords, provider_query
from udrs.verification import VerificationEngine


class QueryTests(unittest.TestCase):
    def test_sentence_becomes_keywords(self):
        self.assertEqual(keywords("biblioteca leve para processar imagem em Python"), "processing image")
        self.assertEqual(keywords("lightweight Rust image processing library"), "image processing")
        self.assertEqual(keywords("Pillow"), "Pillow")

    def test_provider_specific_query(self):
        self.assertEqual(provider_query("image library in Rust", ["Rust"], "github"), "image language:rust")
        self.assertEqual(provider_query("a sentence here", ["Python"], "pypi"), "a sentence here")


class CratesLicenseTests(unittest.TestCase):
    def test_license_comes_from_the_version_record(self):
        class Http:
            user_agent = "test/1"

            def request_json(self, provider, url, **kwargs):
                if url.endswith("/crates"):
                    return {"crates": [{"id": "image", "max_version": "0.25.10"}]}
                return {"version": {"license": "MIT OR Apache-2.0"}}

        adapter = CratesAdapter(Http())
        adapter.minimum_request_interval = 0
        resource = adapter.search("image")[0]
        self.assertEqual(resource.license_id, "MIT OR Apache-2.0")
        VerificationEngine().verify_license(resource, True)
        self.assertNotEqual(resource.commercial_use, "unknown")


if __name__ == "__main__":
    unittest.main()
