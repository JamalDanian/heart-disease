#!/usr/bin/env python3
"""Serve a local browser interface for the educational heart-disease model."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import heart_disease_model as model


SCRIPT_DIR = Path(__file__).resolve().parent
PAGE = SCRIPT_DIR / "index.html"
MAX_REQUEST_BYTES = 16 * 1024


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            path = PAGE
            content_type = "text/html; charset=utf-8"
        elif self.path == "/heart_disease_model.json":
            path = model.DEFAULT_MODEL
            content_type = "application/json; charset=utf-8"
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        else:
            self.send_error(404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400, "Invalid content length.")
            return
        if length < 1:
            self.send_error(400, "A JSON request body is required.")
            return
        if length > MAX_REQUEST_BYTES:
            self.send_error(413, "Request body is too large.")
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.send_error(400, "Request body must be valid UTF-8 JSON.")
            return
        if not isinstance(payload, dict):
            self.send_error(400, "Request body must be a JSON object.")
            return

        try:
            encoded = model._encode(payload, self.server.artifact["preprocessor"])
        except (TypeError, ValueError) as error:
            self._send_json(400, {"error": str(error)})
            return
        probability = model._probability(
            encoded,
            {
                "intercept": self.server.artifact["intercept"],
                "weights": self.server.artifact["weights"],
            },
        )
        self._send_json(200, {
            "prediction": int(probability >= self.server.artifact["threshold"]),
            "probability": probability,
            "warning": (
                "Synthetic-data demonstration only; not a diagnosis or a forecast "
                "of future disease."
            ),
        })


def main():
    parser = argparse.ArgumentParser(description="Run the local model web interface.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    artifact = model._load_model(model.DEFAULT_MODEL)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.artifact = artifact
    print("Open http://127.0.0.1:{}/ in your browser.".format(args.port))
    print("Synthetic-data educational model; not for clinical use.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping web server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
