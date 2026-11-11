import json
import unittest

from finish_asr_suite import no_words_failure


class ContinuationTests(unittest.TestCase):
    def test_only_known_input_failure_allows_continuing(self):
        self.assertTrue(no_words_failure({"status": "completed"}))
        self.assertTrue(no_words_failure({"status": "failed", "error_body": json.dumps(
            {"code": "CLIENT_ERROR", "message": "ASR_RESPONSE_HAVE_NO_WORDS"})}))
        for body in ('{"message":"Invalid API key"}', 'not json', '{}'):
            self.assertFalse(no_words_failure({"status": "failed", "error_body": body}))


if __name__ == "__main__":
    unittest.main()
