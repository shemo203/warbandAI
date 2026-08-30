"""Small localhost HTTP bridge between WSE2 and future AI services."""

from __future__ import annotations

import json
import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs


HOST = "127.0.0.1"
PORT = 80
LOGGER = logging.getLogger("warband_ai.bridge")


class BridgeRequestHandler(BaseHTTPRequestHandler):
    """Handle the bridge API, accepting form data and returning HTTP responses."""

    server_version = "WarbandAIBridge/0.1"

    def do_GET(self) -> None:  # noqa: N802 - required stdlib handler name
        if self.path != "/health":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return

        LOGGER.info("Health check from %s", self.client_address[0])
        self._send_json(HTTPStatus.OK, {"status": "ok"})

    def do_POST(self) -> None:  # noqa: N802 - required stdlib handler name
        if self.path != "/dialogue":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return

        try:
            payload = self._read_form_body()
            self._validate_dialogue_payload(payload)
        except (UnicodeDecodeError, ValueError) as error:
            LOGGER.warning("Invalid dialogue request from %s: %s", self.client_address[0], error)
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return

        npcname = payload["npcname"]
        LOGGER.info(
            "Dialogue request: npcid=%s npcname=%r relation=%s",
            payload["npcid"],
            npcname,
            payload["relation"],
        )
        self._send_text(HTTPStatus.OK, f"{npcname}: WSE2 connection successful.")

    def _read_form_body(self) -> dict[str, str]:
        content_length = self.headers.get("Content-Length")
        LOGGER.info("Content-Type: %s", self.headers.get("Content-Type"))
        LOGGER.info("Content-Length: %s", content_length)
        LOGGER.info("User-Agent: %s", self.headers.get("User-Agent"))
        if content_length is None:
            raise ValueError("Content-Length header is required")

        try:
            length = int(content_length)
        except ValueError as error:
            raise ValueError("Content-Length must be an integer") from error
        if length < 0:
            raise ValueError("Content-Length cannot be negative")

        body = self.rfile.read(length).decode("utf-8")
        LOGGER.info("RAW POST BODY: %s", body)
        parsed = parse_qs(body, keep_blank_values=True, strict_parsing=True)
        return {field: values[0] for field, values in parsed.items()}

    @staticmethod
    def _validate_dialogue_payload(payload: dict[str, str]) -> None:
        required_fields = ("npcid", "npcname", "relation")
        missing_fields = [field for field in required_fields if field not in payload]
        if missing_fields:
            raise ValueError(f"Missing required field(s): {', '.join(missing_fields)}")
        if not payload["npcname"].strip():
            raise ValueError("npcname must be a non-empty string")

    def _send_json(self, status: HTTPStatus, body: dict[str, Any]) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_text(self, status: HTTPStatus, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: object) -> None:
        """Route stdlib request logs through the application logger."""
        LOGGER.info("%s - %s", self.client_address[0], format % args)


def create_server(host: str = HOST, port: int = PORT) -> ThreadingHTTPServer:
    """Create the bridge server, allowing tests to select an ephemeral port."""
    return ThreadingHTTPServer((host, port), BridgeRequestHandler)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    server = create_server()
    LOGGER.info("Warband AI bridge listening on http://%s:%d", HOST, PORT)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Stopping bridge server")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
