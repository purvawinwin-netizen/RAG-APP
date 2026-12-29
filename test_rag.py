import unittest
from unittest.mock import patch

from rag import REFUSAL, answer_question


class AnswerQuestionCitationTests(unittest.TestCase):
    passages = [
        {"text": "The deposit is returned within 30 days.", "page": 2, "score": 0.9},
        {"text": "Contact the office with questions.", "page": 4, "score": 0.7},
    ]

    def get_answer(self, model_reply):
        with patch("rag.search", return_value=self.passages):
            with patch("rag.ask_groq", return_value=model_reply):
                return answer_question("When is the deposit returned?", None, [])

    def test_preserves_answer_with_retrieved_page_citation(self):
        result = self.get_answer(
            '{"answer": "Within 30 days.", "cited_page": 2, "found": true}'
        )

        self.assertTrue(result["found"])
        self.assertEqual(result["answer"], "Within 30 days.")
        self.assertEqual(result["cited_page"], 2)

    def test_refuses_answer_with_unretrieved_page_citation(self):
        result = self.get_answer(
            '{"answer": "Within 30 days.", "cited_page": 3, "found": true}'
        )

        self.assertFalse(result["found"])
        self.assertEqual(result["answer"], REFUSAL)
        self.assertIsNone(result["cited_page"])

    def test_refuses_answer_with_missing_citation(self):
        result = self.get_answer('{"answer": "Within 30 days.", "found": true}')

        self.assertFalse(result["found"])
        self.assertEqual(result["answer"], REFUSAL)
        self.assertIsNone(result["cited_page"])

    def test_refuses_answer_with_string_page_citation(self):
        result = self.get_answer(
            '{"answer": "Within 30 days.", "cited_page": "2", "found": true}'
        )

        self.assertFalse(result["found"])
        self.assertEqual(result["answer"], REFUSAL)
        self.assertIsNone(result["cited_page"])


if __name__ == "__main__":
    unittest.main()
