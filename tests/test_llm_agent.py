import json
import os
import tempfile
import unittest
from unittest import mock

from python.llm_agent import DeepSeekAgent, LlmAgentError, _build_valid_actions, _extract_json_object


def _write_env(tmpdir, body):
    path = os.path.join(tmpdir, ".env")
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    return path


class FakeAgent(DeepSeekAgent):
    def __init__(self, response_text, env_path):
        super().__init__(logger=None, env_path=env_path)
        self._response_text = response_text

    def _request(self, messages):
        return self._response_text


class LlmAgentTests(unittest.TestCase):
    def test_extract_json_from_fenced_block(self):
        payload = _extract_json_object("""```json\n{"action":"end_turn","args":{}}\n```""")
        self.assertEqual(payload["action"], "end_turn")

    def test_missing_env_key_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = _write_env(
                tmpdir,
                "DEEPSEEK_BASE_URL=https://api.deepseek.com\nDEEPSEEK_MODEL=deepseek-chat\n",
            )
            with self.assertRaises(LlmAgentError):
                DeepSeekAgent(env_path=env_path)

    def test_map_select_accepts_valid_action(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = _write_env(
                tmpdir,
                "DEEPSEEK_API_KEY=test\nDEEPSEEK_BASE_URL=https://api.deepseek.com\nDEEPSEEK_MODEL=deepseek-chat\n",
            )
            agent = FakeAgent('{"action":"select_map_node","args":{"col":1,"row":3}}', env_path)
            state = {
                "decision": "map_select",
                "player": {"hp": 60, "max_hp": 80, "gold": 99, "deck_size": 12, "relics": [], "potions": []},
                "choices": [
                    {"col": 1, "row": 3, "type": "Monster"},
                    {"col": 2, "row": 3, "type": "RestSite"},
                ],
            }
            result = agent.decide(state)
            self.assertEqual(result["action"], "select_map_node")
            self.assertEqual(result["args"], {"col": 1, "row": 3})

    def test_invalid_combat_action_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = _write_env(
                tmpdir,
                "DEEPSEEK_API_KEY=test\nDEEPSEEK_BASE_URL=https://api.deepseek.com\nDEEPSEEK_MODEL=deepseek-chat\n",
            )
            agent = FakeAgent('{"action":"play_card","args":{"card_index":99}}', env_path)
            state = {
                "decision": "combat_play",
                "energy": 1,
                "player": {"hp": 60, "max_hp": 80, "gold": 99, "deck_size": 12, "relics": [], "potions": []},
                "hand": [
                    {"index": 0, "name": "Strike", "type": "Attack", "cost": 1, "can_play": True, "target_type": "AnyEnemy"},
                ],
                "enemies": [
                    {"index": 0, "name": "Cultist", "hp": 50, "max_hp": 50, "intents": [], "powers": []},
                ],
            }
            with self.assertRaises(LlmAgentError):
                agent.decide(state)

    def test_card_select_list_indices_are_normalized(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = _write_env(
                tmpdir,
                "DEEPSEEK_API_KEY=test\nDEEPSEEK_BASE_URL=https://api.deepseek.com\nDEEPSEEK_MODEL=deepseek-chat\n",
            )
            agent = FakeAgent('{"action":"select_cards","args":{"indices":[0]}}', env_path)
            state = {
                "decision": "card_select",
                "min_select": 1,
                "max_select": 1,
                "player": {"hp": 60, "max_hp": 80, "gold": 99, "deck_size": 12, "relics": [], "potions": []},
                "cards": [
                    {"index": 0, "name": "Strike", "type": "Attack", "cost": 1},
                    {"index": 1, "name": "Defend", "type": "Skill", "cost": 1},
                ],
            }
            result = agent.decide(state)
            self.assertEqual(result["args"]["indices"], "0")

    def test_http_integration_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = _write_env(
                tmpdir,
                "\n".join([
                    "DEEPSEEK_API_KEY=test",
                    "DEEPSEEK_BASE_URL=https://api.deepseek.com",
                    "DEEPSEEK_MODEL=deepseek-chat",
                    "",
                ]),
            )
            agent = DeepSeekAgent(logger=None, env_path=env_path)
            state = {
                "decision": "map_select",
                "player": {"hp": 60, "max_hp": 80, "gold": 99, "deck_size": 12, "relics": [], "potions": []},
                "choices": [
                    {"col": 1, "row": 3, "type": "Monster"},
                    {"col": 2, "row": 3, "type": "RestSite"},
                ],
            }

            seen = {}

            class FakeResponse:
                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return False

                def read(self):
                    payload = {
                        "choices": [
                            {"message": {"content": '{"action":"select_map_node","args":{"col":2,"row":3}}'}}
                        ]
                    }
                    return json.dumps(payload).encode("utf-8")

            def fake_urlopen(req, timeout):
                body = json.loads(req.data.decode("utf-8"))
                seen["model"] = body["model"]
                seen["timeout"] = timeout
                return FakeResponse()

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                result = agent.decide(state)

            self.assertEqual(seen["model"], "deepseek-chat")
            self.assertEqual(seen["timeout"], 30)
            self.assertEqual(result["args"], {"col": 2, "row": 3})

    def test_shop_valid_actions_only_include_affordable_entries(self):
        state = {
            "decision": "shop",
            "player": {"hp": 66, "max_hp": 80, "gold": 130, "deck_size": 13, "relics": [], "potions": []},
            "cards": [
                {"index": 0, "name": "Affordable Card", "cost": 50, "is_stocked": True},
                {"index": 1, "name": "Expensive Card", "cost": 150, "is_stocked": True},
            ],
            "relics": [
                {"index": 0, "name": "Affordable Relic", "cost": 100, "is_stocked": True},
                {"index": 1, "name": "Expensive Relic", "cost": 180, "is_stocked": True},
            ],
            "potions": [
                {"index": 0, "name": "Affordable Potion", "cost": 75, "is_stocked": True},
                {"index": 1, "name": "Expensive Potion", "cost": 200, "is_stocked": True},
            ],
            "card_removal_cost": 140,
        }

        actions = _build_valid_actions(state)
        labels = {action["label"] for action in actions}

        self.assertIn("buy card Affordable Card", labels)
        self.assertIn("buy relic Affordable Relic", labels)
        self.assertIn("buy potion Affordable Potion", labels)
        self.assertIn("leave shop", labels)
        self.assertNotIn("buy card Expensive Card", labels)
        self.assertNotIn("buy relic Expensive Relic", labels)
        self.assertNotIn("buy potion Expensive Potion", labels)
        self.assertNotIn("remove a card", labels)


if __name__ == "__main__":
    unittest.main()
