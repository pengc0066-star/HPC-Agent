import unittest

from app.brain import LLMBrain
from app.models import APIConfig


class BrainParsingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.brain = LLMBrain(
            APIConfig(
                provider="test",
                api_key="x",
                base_url="https://example.invalid",
                model="test-model",
            )
        )

    def test_parse_plain_json(self) -> None:
        payload = self.brain._parse_json('{"action_type":"PROBE_ENV","rationale":"ok"}')
        self.assertEqual(payload["action_type"], "PROBE_ENV")

    def test_parse_json_code_fence(self) -> None:
        payload = self.brain._parse_json(
            "```json\n{\"action_type\":\"WRITE_SLURM\",\"rationale\":\"rewrite\"}\n```"
        )
        self.assertEqual(payload["action_type"], "WRITE_SLURM")

    def test_extract_json_from_extra_text(self) -> None:
        payload = self.brain._parse_json(
            'Here is the action:\n{"action_type":"FINISH","rationale":"done"}\nThanks'
        )
        self.assertEqual(payload["action_type"], "FINISH")


if __name__ == "__main__":
    unittest.main()
