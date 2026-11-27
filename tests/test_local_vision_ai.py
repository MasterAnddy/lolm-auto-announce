from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

from local_vision_ai import LANES, LocalAIError, LocalVisionAIClient, normalize_spell
from summoner_data import SPELL_DATA


DEFAULT_MODEL = "qwen3-vl:8b"


class LocalAISpellLocaleTests(unittest.TestCase):
    def test_every_configured_spell_alias_is_accepted_by_ai_validation(self) -> None:
        for canonical, data in SPELL_DATA.items():
            for alias in data["aliases"]:
                with self.subTest(canonical=canonical, alias=alias):
                    self.assertEqual(normalize_spell(alias), canonical)


def _lane(
    hero: str | None = None,
    confidence: float = 0.0,
    spells: list[dict[str, Any] | str] | None = None,
) -> dict[str, Any]:
    return {
        "hero": hero,
        "hero_confidence": confidence,
        "summoner_spells": list(spells or ()),
    }


def _match_result(**lane_overrides: dict[str, Any]) -> dict[str, Any]:
    lanes = {lane: _lane() for lane in LANES}
    lanes.update(lane_overrides)
    return {
        "screen_type": "in_game_scoreboard",
        "enemy_side": "right",
        "confidence": 0.94,
        "lanes": lanes,
        "explanation": "mock result",
    }


def _completion(content: str) -> bytes:
    return json.dumps(
        {"choices": [{"message": {"content": content}}]},
        ensure_ascii=False,
    ).encode("utf-8")


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        server = self.server
        assert isinstance(server, _MockOpenAIServer)
        server.get_paths.append(self.path)
        if self.path != "/v1/models":
            self._send_json(404, {"error": "not found"})
            return
        self._send_json(200, {"data": [{"id": server.model_id}]})

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        server = self.server
        assert isinstance(server, _MockOpenAIServer)
        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = {"_invalid_body": raw_body.decode("utf-8", "replace")}
        server.post_requests.append({
            "path": self.path,
            "headers": dict(self.headers),
            "payload": payload,
        })
        if server.chat_delay:
            time.sleep(server.chat_delay)
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        try:
            self._send_bytes(server.chat_status, server.chat_response)
        except OSError:
            # A timeout test intentionally closes the client socket first.
            pass

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        self._send_bytes(
            status,
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )

    def _send_bytes(self, status: int, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, _format: str, *_args: object) -> None:
        return


class _MockOpenAIServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _MockOpenAIHandler)
        self.model_id = DEFAULT_MODEL
        self.chat_status = 200
        self.chat_response = _completion(json.dumps(_match_result()))
        self.chat_delay = 0.0
        self.get_paths: list[str] = []
        self.post_requests: list[dict[str, Any]] = []

    @property
    def endpoint(self) -> str:
        host, port = self.server_address
        return f"http://{host}:{port}/v1"


class LocalVisionAIMockServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _MockOpenAIServer()
        self.server_thread = threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.05),
            name="mock-openai-server",
            daemon=True,
        )
        self.server_thread.start()
        self.temporary = tempfile.TemporaryDirectory()
        self.client = self._make_client()
        self.image = Image.new("RGB", (48, 32), (25, 50, 75))

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(timeout=2)
        self.temporary.cleanup()

    def _make_client(
        self,
        *,
        endpoint: str | None = None,
        timeout_seconds: int = 60,
        include_model: bool = False,
    ) -> LocalVisionAIClient:
        payload: dict[str, Any] = {
            "enabled": True,
            "endpoint": endpoint or self.server.endpoint,
            "timeout_seconds": timeout_seconds,
        }
        if include_model:
            payload["model"] = DEFAULT_MODEL
        path = Path(self.temporary.name) / f"config-{len(list(Path(self.temporary.name).iterdir()))}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return LocalVisionAIClient(path)

    def _set_content(self, content: str) -> None:
        self.server.chat_response = _completion(content)

    def _analyze(self) -> dict[str, Any]:
        return self.client.analyze_match_image(
            self.image,
            expected_screen_type="in_game_scoreboard",
            enemy_side="right",
        )

    def test_availability_status_reports_ready(self) -> None:
        detail = self.client.availability_status(force=True)

        self.assertEqual(detail["status"], "ready")
        self.assertEqual(detail["model"], DEFAULT_MODEL)
        self.assertTrue(self.client.available())

    def test_availability_status_reports_missing_model_with_pull_command(self) -> None:
        self.server.model_id = "some-other-model:latest"

        detail = self.client.availability_status(force=True)

        self.assertEqual(detail["status"], "model_missing")
        self.assertIn(DEFAULT_MODEL, detail["message"])
        self.assertIn(f"ollama pull {DEFAULT_MODEL}", detail["message"])
        self.assertEqual(detail["available_models"], ["some-other-model:latest"])
        with self.assertRaises(LocalAIError) as raised:
            self._analyze()
        self.assertEqual(raised.exception.status, "model_missing")

    def test_availability_status_reports_disabled(self) -> None:
        path = Path(self.temporary.name) / "disabled.json"
        path.write_text(json.dumps({
            "enabled": False,
            "endpoint": self.server.endpoint,
            "model": DEFAULT_MODEL,
        }), encoding="utf-8")
        client = LocalVisionAIClient(path)

        detail = client.availability_status(force=True)

        self.assertEqual(detail["status"], "disabled")
        self.assertIn("关闭", detail["message"])
        self.assertFalse(client.available())

    def test_openai_compatible_success_and_request_payload(self) -> None:
        raw = _match_result(
            TOP=_lane("Garen", 0.94, [{"name": "Flash", "confidence": 0.91}]),
            JG=_lane("LeeSin", 0.96, [{"name": "Smite", "confidence": 0.97}]),
            MID=_lane("Ahri", 0.92),
        )
        self._set_content(json.dumps(raw, ensure_ascii=False))

        result = self._analyze()

        self.assertEqual(self.server.get_paths, ["/v1/models"])
        self.assertEqual(len(self.server.post_requests), 1)
        request = self.server.post_requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        payload = request["payload"]
        self.assertEqual(payload["model"], DEFAULT_MODEL)
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["reasoning_effort"], "none")
        content = payload["messages"][0]["content"]
        image_item = next(item for item in content if item["type"] == "image_url")
        self.assertTrue(
            image_item["image_url"]["url"].startswith("data:image/jpeg;base64,")
        )
        self.assertEqual(result["lanes"]["TOP"]["hero"]["english"], "Garen")
        self.assertEqual(result["lanes"]["JG"]["hero"]["english"], "LeeSin")
        self.assertEqual(result["lanes"]["TOP"]["summoner_spells"][0]["name"], "闪现")
        self.assertEqual(result["lanes"]["JG"]["summoner_spells"][0]["name"], "惩戒")

    def test_validator_recovers_lane_objects_emitted_at_json_root(self) -> None:
        validated = self.client._validate_match_result({
            "screen_type": "loading_screen",
            "enemy_side": "single_team",
            "confidence": 0.95,
            "lanes": {"TOP": _lane("Garen", 0.94)},
            "JG": _lane("LeeSin", 0.96),
            "MID": _lane("Ahri", 0.93),
        })

        self.assertEqual(validated["lanes"]["TOP"]["hero"]["english"], "Garen")
        self.assertEqual(validated["lanes"]["JG"]["hero"]["english"], "LeeSin")
        self.assertEqual(validated["lanes"]["MID"]["hero"]["english"], "Ahri")

    def test_markdown_fenced_json_is_rejected(self) -> None:
        content = json.dumps(_match_result(TOP=_lane("Garen", 0.94)), ensure_ascii=False)
        self._set_content(f"```json\n{content}\n```")

        with self.assertRaises(LocalAIError):
            self._analyze()

    def test_explanatory_text_around_json_is_rejected(self) -> None:
        content = json.dumps(_match_result(TOP=_lane("Garen", 0.94)), ensure_ascii=False)
        self._set_content(f"Here is the requested result:\n{content}\nDone.")

        with self.assertRaises(LocalAIError):
            self._analyze()

    def test_invalid_json_is_rejected(self) -> None:
        self._set_content('{"screen_type":"in_game_scoreboard","lanes":')

        with self.assertRaises(LocalAIError):
            self._analyze()

    def test_missing_openai_choices_is_rejected(self) -> None:
        self.server.chat_response = json.dumps({"id": "missing-choices"}).encode("utf-8")

        with self.assertRaises(LocalAIError):
            self._analyze()

    def test_request_timeout_is_wrapped_as_local_ai_error(self) -> None:
        # The implementation deliberately clamps timeout_seconds to at least three.
        self.client = self._make_client(timeout_seconds=3)
        self.server.chat_delay = 3.25

        started = time.monotonic()
        with self.assertRaises(LocalAIError):
            self._analyze()
        self.assertLess(time.monotonic() - started, 6.0)

    def test_unknown_hero_is_discarded_and_confidence_reset(self) -> None:
        self._set_content(json.dumps(_match_result(
            TOP=_lane("DefinitelyNotAWildRiftHero", 0.99),
            JG=_lane("LeeSin", 0.96),
        )))

        result = self._analyze()

        self.assertIsNone(result["lanes"]["TOP"]["hero"])
        self.assertEqual(result["lanes"]["TOP"]["hero_confidence"], 0.0)
        self.assertEqual(result["lanes"]["JG"]["hero"]["english"], "LeeSin")

    def test_duplicate_hero_keeps_only_highest_confidence_lane(self) -> None:
        raw = _match_result(
            TOP=_lane("Garen", 0.88),
            JG=_lane("Garen", 0.96),
            MID=_lane("Ahri", 0.93),
        )
        raw["lanes"]["ILLEGAL"] = _lane("Jinx", 1.0)
        self._set_content(json.dumps(raw, ensure_ascii=False))

        result = self._analyze()

        assigned = [
            (lane, lane_data["hero"]["english"])
            for lane, lane_data in result["lanes"].items()
            if lane_data["hero"]
        ]
        self.assertEqual(set(result["lanes"]), set(LANES))
        self.assertNotIn("ILLEGAL", result["lanes"])
        self.assertEqual([lane for lane, hero in assigned if hero == "Garen"], ["JG"])

    def test_spells_are_normalized_and_duplicates_removed(self) -> None:
        self._set_content(json.dumps(_match_result(
            TOP=_lane("Garen", 0.94, [
                {"name": "Flash", "confidence": 0.91},
                {"name": "闪现", "confidence": 0.88},
                {"name": "not-a-spell", "confidence": 1.0},
            ]),
            JG=_lane("LeeSin", 0.96, [
                {"name": "Smite", "confidence": 1.5},
                {"name": "Ignite", "confidence": -2},
            ]),
        ), ensure_ascii=False))

        result = self._analyze()

        self.assertEqual(
            result["lanes"]["TOP"]["summoner_spells"],
            [{"name": "闪现", "confidence": 0.91}],
        )
        self.assertEqual(
            result["lanes"]["JG"]["summoner_spells"],
            [
                {"name": "惩戒", "confidence": 1.0},
                {"name": "点燃", "confidence": 0.0},
            ],
        )


class LocalVisionAIEndpointSafetyTests(unittest.TestCase):
    def _write_config(self, directory: str, endpoint: str) -> Path:
        path = Path(directory) / "local-ai.json"
        path.write_text(json.dumps({
            "enabled": True,
            "endpoint": endpoint,
            "model": DEFAULT_MODEL,
            "timeout_seconds": 3,
        }), encoding="utf-8")
        return path

    def test_public_ip_endpoint_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = self._write_config(temporary, "http://8.8.8.8:11434/v1")
            with self.assertRaises(LocalAIError):
                LocalVisionAIClient(path)

    def test_connection_failure_is_reported_without_raw_exception(self) -> None:
        # Keep an ephemeral loopback port bound but not listening, making refusal deterministic.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
            with tempfile.TemporaryDirectory() as temporary:
                path = self._write_config(temporary, f"http://127.0.0.1:{port}/v1")
                client = LocalVisionAIClient(path)

                detail = client.availability_status(force=True)
                self.assertEqual(detail["status"], "endpoint_unreachable")
                self.assertIn("Ollama", detail["message"])
                self.assertFalse(client.available())
                with self.assertRaises(LocalAIError) as raised:
                    client.analyze_match_image(
                        Image.new("RGB", (16, 16), "black"),
                        expected_screen_type="loading_screen",
                        enemy_side="bottom",
                    )
                self.assertEqual(raised.exception.status, "endpoint_unreachable")
                self.assertIn("安装并启动 Ollama", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
