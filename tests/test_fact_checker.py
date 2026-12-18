import json
import unittest
from unittest.mock import Mock, patch

from fact_checker import FactCheckError, check_claim_with_gemini


class FactCheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.evidence = [
            {
                "title": "A fact-check article",
                "link": "https://example.com/fact-check",
                "source": "Example News",
                "published": "2026-01-01",
                "description": "The claim is false.",
            }
        ]
        self.result = {
            "verdict": "FAKE",
            "confidence": 92,
            "reasoning": "The cited article contradicts the claim.",
            "source_indexes": [1],
        }

    @patch("fact_checker.requests.post")
    def test_sends_text_only_request_and_parses_verdict(self, post: Mock) -> None:
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": json.dumps(self.result)}],
                    }
                }
            ]
        }
        post.return_value = response

        result = check_claim_with_gemini(
            "A specific claim",
            "",
            self.evidence,
            "test-key",
            "gemini-3.5-flash-lite",
        )

        expected = dict(self.result, model_used="gemini-3.5-flash-lite")
        self.assertEqual(result, expected)
        request = post.call_args.kwargs
        self.assertEqual(request["headers"], {"x-goog-api-key": "test-key"})
        self.assertNotIn("params", request)
        self.assertEqual(
            request["json"]["generationConfig"]["responseMimeType"],
            "application/json",
        )
        self.assertNotIn("tools", request["json"])

    @patch("fact_checker.requests.post")
    def test_falls_back_when_primary_model_is_overloaded(self, post: Mock) -> None:
        overloaded = Mock()
        overloaded.status_code = 503
        overloaded.json.return_value = {
            "error": {"message": "Temporarily overloaded"},
        }

        fallback = Mock()
        fallback.status_code = 200
        fallback.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": json.dumps(self.result)}],
                    }
                }
            ]
        }
        post.side_effect = [overloaded, fallback]

        result = check_claim_with_gemini(
            "A specific claim",
            "",
            self.evidence,
            "test-key",
            "gemini-3.5-flash-lite",
        )

        self.assertEqual(result["model_used"], "gemini-4-hydrogen")
        self.assertIn("gemini-4-hydrogen", post.call_args_list[1].args[0])

    @patch("fact_checker.requests.post")
    def test_rejects_unknown_evidence_reference(self, post: Mock) -> None:
        response = Mock()
        response.status_code = 200
        invalid_result = dict(self.result, source_indexes=[2])
        response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": json.dumps(invalid_result)}],
                    }
                }
            ]
        }
        post.return_value = response

        with self.assertRaisesRegex(FactCheckError, "invalid evidence references"):
            check_claim_with_gemini(
                "A specific claim",
                "",
                self.evidence,
                "test-key",
                "gemini-3.5-flash-lite",
            )

    @patch("fact_checker.requests.post")
    def test_reports_api_quota_errors(self, post: Mock) -> None:
        response = Mock()
        response.status_code = 429
        response.json.return_value = {
            "error": {"message": "Quota exceeded"},
        }
        post.return_value = response

        with self.assertRaisesRegex(FactCheckError, "HTTP 429: Quota exceeded"):
            check_claim_with_gemini(
                "A specific claim",
                "",
                self.evidence,
                "test-key",
                "gemini-3.5-flash-lite",
            )


if __name__ == "__main__":
    unittest.main()
