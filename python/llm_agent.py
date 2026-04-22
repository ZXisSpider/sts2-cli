#!/usr/bin/env python3
"""DeepSeek-backed decision maker for sts2-cli."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from itertools import combinations
from typing import Any


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(ROOT, ".env")
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
HTTP_TIMEOUT_SECONDS = 30


class LlmAgentError(RuntimeError):
    """Raised when the LLM client fails or returns an invalid action."""


def _load_dotenv(path: str) -> dict[str, str]:
    """Load a tiny .env file without external dependencies."""
    if not os.path.isfile(path):
        raise LlmAgentError(f"Missing config file: {path}")

    result: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'").strip('"')
            result[key] = value
    return result


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from plain text or fenced code."""
    if not text:
        raise LlmAgentError("Empty LLM response")

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    else:
        candidate = text.strip()
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start >= 0 and end >= start:
            candidate = candidate[start:end + 1]

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LlmAgentError(f"Failed to parse LLM JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LlmAgentError("LLM response must be a JSON object")
    return parsed


def _compact_card(card: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": card.get("index"),
        "name": card.get("name"),
        "type": card.get("type"),
        "cost": card.get("cost"),
        "target_type": card.get("target_type"),
        "can_play": card.get("can_play"),
        "keywords": card.get("keywords") or [],
        "stats": card.get("stats") or {},
        "description": card.get("description"),
    }


def _compact_enemy(enemy: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": enemy.get("index"),
        "name": enemy.get("name"),
        "hp": enemy.get("hp"),
        "max_hp": enemy.get("max_hp"),
        "block": enemy.get("block", 0),
        "intents": enemy.get("intents") or [],
        "powers": enemy.get("powers") or [],
    }


def _compact_potion(potion: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": potion.get("index"),
        "name": potion.get("name"),
        "description": potion.get("description"),
        "vars": potion.get("vars") or {},
        "target_type": potion.get("target_type"),
    }


def _compact_option(option: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": option.get("index"),
        "name": option.get("name"),
        "title": option.get("title"),
        "description": option.get("description"),
        "option_id": option.get("option_id"),
        "is_enabled": option.get("is_enabled", True),
        "is_locked": option.get("is_locked", False),
        "vars": option.get("vars") or {},
    }


def _normalize_indices_arg(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(v, int) for v in value):
        return ",".join(str(v) for v in value)
    raise LlmAgentError("select_cards args.indices must be a string or list[int]")


def _build_valid_actions(state: dict[str, Any]) -> list[dict[str, Any]]:
    decision = state.get("decision")
    player = state.get("player", {})
    gold = player.get("gold", 0)
    valid: list[dict[str, Any]] = []

    if decision == "map_select":
        for choice in state.get("choices", []):
            valid.append({
                "action": "select_map_node",
                "args": {"col": choice["col"], "row": choice["row"]},
                "label": choice.get("type", "node"),
            })
        return valid

    if decision == "combat_play":
        energy = state.get("energy", 0)
        enemies = state.get("enemies", [])
        for card in state.get("hand", []):
            if not card.get("can_play") or card.get("cost", 99) > energy:
                continue
            base = {
                "card_index": card["index"],
            }
            if card.get("target_type") == "AnyEnemy":
                for enemy in enemies:
                    valid.append({
                        "action": "play_card",
                        "args": {"card_index": card["index"], "target_index": enemy["index"]},
                        "label": f"play {card.get('name')} -> {enemy.get('name')}",
                    })
            else:
                valid.append({
                    "action": "play_card",
                    "args": base,
                    "label": f"play {card.get('name')}",
                })

        valid.append({"action": "end_turn", "args": {}, "label": "end turn"})

        for potion in player.get("potions", []):
            if not potion:
                continue
            target_type = potion.get("target_type")
            if target_type == "AnyEnemy":
                for enemy in enemies:
                    valid.append({
                        "action": "use_potion",
                        "args": {"potion_index": potion["index"], "target_index": enemy["index"]},
                        "label": f"use potion {potion.get('name')} -> {enemy.get('name')}",
                    })
            else:
                valid.append({
                    "action": "use_potion",
                    "args": {"potion_index": potion["index"]},
                    "label": f"use potion {potion.get('name')}",
                })
        return valid

    if decision == "card_reward":
        for card in state.get("cards", []):
            valid.append({
                "action": "select_card_reward",
                "args": {"card_index": card["index"]},
                "label": f"take {card.get('name')}",
            })
        valid.append({"action": "skip_card_reward", "args": {}, "label": "skip reward"})
        return valid

    if decision == "bundle_select":
        for bundle in state.get("bundles", []):
            valid.append({
                "action": "select_bundle",
                "args": {"bundle_index": bundle["index"]},
                "label": f"bundle {bundle['index']}",
            })
        return valid

    if decision == "card_select":
        cards = state.get("cards", [])
        min_select = state.get("min_select", 1)
        max_select = state.get("max_select", 1)
        indices = [card["index"] for card in cards]

        # Generate all legal combinations up to a safe bound.
        max_combinations = 64
        combo_count = 0
        for size in range(min_select, max_select + 1):
            for combo in combinations(indices, size):
                valid.append({
                    "action": "select_cards",
                    "args": {"indices": ",".join(str(i) for i in combo)},
                    "label": f"select {','.join(str(i) for i in combo)}",
                })
                combo_count += 1
                if combo_count >= max_combinations:
                    break
            if combo_count >= max_combinations:
                break

        if min_select == 0:
            valid.append({"action": "skip_select", "args": {}, "label": "skip selection"})
        return valid

    if decision == "shop":
        for card in state.get("cards", []):
            if card.get("is_stocked") and card.get("cost", gold + 1) <= gold:
                valid.append({
                    "action": "buy_card",
                    "args": {"card_index": card["index"]},
                    "label": f"buy card {card.get('name')}",
                })
        for relic in state.get("relics", []):
            if relic.get("is_stocked") and relic.get("cost", gold + 1) <= gold:
                valid.append({
                    "action": "buy_relic",
                    "args": {"relic_index": relic["index"]},
                    "label": f"buy relic {relic.get('name')}",
                })
        for potion in state.get("potions", []):
            if potion.get("is_stocked") and potion.get("cost", gold + 1) <= gold:
                valid.append({
                    "action": "buy_potion",
                    "args": {"potion_index": potion["index"]},
                    "label": f"buy potion {potion.get('name')}",
                })
        if state.get("card_removal_cost") and state.get("card_removal_cost", gold + 1) <= gold:
            valid.append({"action": "remove_card", "args": {}, "label": "remove a card"})
        valid.append({"action": "leave_room", "args": {}, "label": "leave shop"})
        return valid

    if decision == "rest_site":
        for option in state.get("options", []):
            if option.get("is_enabled"):
                valid.append({
                    "action": "choose_option",
                    "args": {"option_index": option["index"]},
                    "label": option.get("option_id", f"option {option['index']}"),
                })
        return valid

    if decision == "event_choice":
        for option in state.get("options", []):
            if not option.get("is_locked"):
                valid.append({
                    "action": "choose_option",
                    "args": {"option_index": option["index"]},
                    "label": option.get("title") or option.get("name") or f"option {option['index']}",
                })
        valid.append({"action": "leave_room", "args": {}, "label": "leave event"})
        return valid

    return valid


def _compress_state(state: dict[str, Any]) -> dict[str, Any]:
    decision = state.get("decision")
    player = state.get("player", {})
    compressed = {
        "decision": decision,
        "context": state.get("context") or {},
        "player": {
            "name": player.get("name"),
            "hp": player.get("hp"),
            "max_hp": player.get("max_hp"),
            "block": player.get("block", 0),
            "gold": player.get("gold"),
            "deck_size": player.get("deck_size"),
            "relics": [relic.get("name") for relic in player.get("relics", [])],
            "potions": [_compact_potion(potion) for potion in player.get("potions", []) if potion],
        },
    }

    if decision == "map_select":
        compressed["choices"] = [
            {"col": choice["col"], "row": choice["row"], "type": choice.get("type")}
            for choice in state.get("choices", [])
        ]
    elif decision == "combat_play":
        compressed["round"] = state.get("round")
        compressed["energy"] = state.get("energy")
        compressed["max_energy"] = state.get("max_energy")
        compressed["draw_pile_count"] = state.get("draw_pile_count")
        compressed["discard_pile_count"] = state.get("discard_pile_count")
        compressed["player_powers"] = state.get("player_powers") or []
        compressed["hand"] = [_compact_card(card) for card in state.get("hand", [])]
        compressed["enemies"] = [_compact_enemy(enemy) for enemy in state.get("enemies", [])]
    elif decision == "card_reward":
        compressed["cards"] = [_compact_card(card) for card in state.get("cards", [])]
    elif decision == "bundle_select":
        compressed["bundles"] = [
            {
                "index": bundle["index"],
                "cards": [_compact_card(card) for card in bundle.get("cards", [])],
            }
            for bundle in state.get("bundles", [])
        ]
    elif decision == "card_select":
        compressed["min_select"] = state.get("min_select")
        compressed["max_select"] = state.get("max_select")
        compressed["cards"] = [_compact_card(card) for card in state.get("cards", [])]
    elif decision == "shop":
        compressed["cards"] = [
            {
                "index": card["index"],
                "name": card.get("name"),
                "cost": card.get("cost"),
                "card_cost": card.get("card_cost"),
                "type": card.get("type"),
                "description": card.get("description"),
                "is_stocked": card.get("is_stocked"),
            }
            for card in state.get("cards", [])
            if card.get("is_stocked")
        ]
        compressed["relics"] = [
            {
                "index": relic["index"],
                "name": relic.get("name"),
                "cost": relic.get("cost"),
                "description": relic.get("description"),
                "is_stocked": relic.get("is_stocked"),
            }
            for relic in state.get("relics", [])
            if relic.get("is_stocked")
        ]
        compressed["potions"] = [
            {
                "index": potion["index"],
                "name": potion.get("name"),
                "cost": potion.get("cost"),
                "description": potion.get("description"),
                "is_stocked": potion.get("is_stocked"),
            }
            for potion in state.get("potions", [])
            if potion.get("is_stocked")
        ]
        compressed["card_removal_cost"] = state.get("card_removal_cost")
    elif decision in ("rest_site", "event_choice"):
        compressed["options"] = [_compact_option(option) for option in state.get("options", [])]
        if decision == "event_choice":
            compressed["event_name"] = state.get("event_name")
            compressed["description"] = state.get("description")

    compressed["valid_actions"] = _build_valid_actions(state)
    return compressed


def _normalize_action_payload(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    action = payload.get("action")
    args = payload.get("args") or {}
    if not isinstance(action, str) or not action:
        raise LlmAgentError("LLM response is missing action")
    if not isinstance(args, dict):
        raise LlmAgentError("LLM response args must be an object")
    if action == "select_cards" and "indices" in args:
        args = dict(args)
        args["indices"] = _normalize_indices_arg(args["indices"])
    return action, args


class DeepSeekAgent:
    """Decision maker that queries a DeepSeek-compatible chat completion API."""

    def __init__(self, logger=None, env_path: str = ENV_PATH):
        env = _load_dotenv(env_path)
        self.api_key = env.get("DEEPSEEK_API_KEY")
        self.base_url = (env.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = env.get("DEEPSEEK_MODEL") or DEFAULT_MODEL
        self.logger = logger

        missing = [
            key
            for key, value in (
                ("DEEPSEEK_API_KEY", self.api_key),
                ("DEEPSEEK_BASE_URL", self.base_url),
                ("DEEPSEEK_MODEL", self.model),
            )
            if not value
        ]
        if missing:
            joined = ", ".join(missing)
            raise LlmAgentError(f"Missing DeepSeek config: {joined}")

    def _build_messages(self, state: dict[str, Any]) -> list[dict[str, str]]:
        compressed = _compress_state(state)
        system = (
            "You are a Slay the Spire 2 game-playing agent. "
            "Pick exactly one action from valid_actions. "
            "Return only a single JSON object like "
            '{"action":"play_card","args":{"card_index":0}}. '
            "Do not explain. Do not add markdown. Do not invent actions or args."
        )
        user = (
            "Current state:\n"
            f"{json.dumps(compressed, ensure_ascii=False, separators=(',', ':'))}\n\n"
            "Return exactly one valid action."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _request(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": messages,
        }

        if self.logger:
            self.logger.log_event("llm_request", {
                "model": self.model,
                "messages": messages,
            })

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LlmAgentError(f"DeepSeek HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LlmAgentError(f"DeepSeek request failed: {exc.reason}") from exc

        try:
            parsed = json.loads(raw)
            text = parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LlmAgentError(f"Unexpected DeepSeek response: {raw[:500]}") from exc

        if self.logger:
            self.logger.log_event("llm_response", {
                "content": text,
            })
        return text

    def _validate_action(self, state: dict[str, Any], action: str, args: dict[str, Any]) -> dict[str, Any]:
        valid_actions = _build_valid_actions(state)
        for candidate in valid_actions:
            if candidate["action"] == action and candidate.get("args", {}) == args:
                return {"action": action, "args": args}
        raise LlmAgentError(
            f"LLM returned invalid action for decision {state.get('decision')}: "
            f"{json.dumps({'action': action, 'args': args}, ensure_ascii=False)}"
        )

    def decide(self, state: dict[str, Any]) -> dict[str, Any]:
        messages = self._build_messages(state)
        text = self._request(messages)
        payload = _extract_json_object(text)
        action, args = _normalize_action_payload(payload)
        return self._validate_action(state, action, args)
