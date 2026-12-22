#!/usr/bin/env python3
"""Minimal stand-in for llama-server, used by the fleet integration tests.

Parses ``--port`` from argv, ignores every other llama-server flag, and serves
the subset of the OpenAI surface the fleet calls: ``/health``,
``/v1/chat/completions`` (streaming, plain, and tool-calling), ``/v1/embeddings``,
``/v1/rerank``, ``/tokenize`` and ``/detokenize``. As llama-server does, a stub started
with ``--pooling rank`` refuses ``/v1/embeddings``, and only such a stub reranks. Vision
OCR reuses the chat endpoint, so a multipart image request gets the same stub answer.
"""

from __future__ import annotations

import base64
import json
import struct
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args: object) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json({"status": "ok"})
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        # llama-swap serves a native route at /upstream/<model>/<route>.
        parts = self.path.split("/", 3)
        self.path = f"/{parts[3]}" if parts[1] == "upstream" else self.path
        if self.path == "/v1/chat/completions":
            if body.get("stream"):
                self._send_sse(["stub", "-chat"])
            elif body.get("tools"):
                # --jinja-style structured tool call: echo the first tool's name.
                tool_name = body["tools"][0]["function"]["name"]
                self._send_json(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "stub_call",
                                            "type": "function",
                                            "function": {
                                                "name": tool_name,
                                                "arguments": "{}",
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                )
            else:
                self._send_json({"choices": [{"message": {"content": "stub-chat"}}]})
        elif self.path == "/tokenize":
            self._send_json({"tokens": [ord(c) for c in body["content"]]})
        elif self.path == "/detokenize":
            self._send_json({"content": "".join(chr(i) for i in body["tokens"])})
        elif self.path == "/v1/rerank":
            if not self.server.rank_pooling:
                self._refuse("This server does not support reranking.")
                return
            results = [
                {"index": i, "relevance_score": float(len(text))}
                for i, text in enumerate(body["documents"])
            ]
            self._send_json({"results": results})
        elif self.path == "/v1/embeddings":
            if self.server.rank_pooling:
                self._refuse("Pooling type 'rank' does not produce embeddings.")
                return
            count = len(body.get("input", []))
            vector = base64.b64encode(struct.pack("<2f", 0.5, 0.5)).decode()
            self._send_json({"data": [{"embedding": vector} for _ in range(count)]})
        else:
            self.send_error(404)

    def _refuse(self, message: str) -> None:
        self._send_json({"error": {"code": 400, "message": message}}, status=400)

    def _send_json(self, payload: dict[str, object], status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_sse(self, tokens: list[str]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for token in tokens:
            chunk = json.dumps({"choices": [{"delta": {"content": token}}]})
            self.wfile.write(f"data: {chunk}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def _port_from_argv(argv: list[str]) -> int:
    for index, arg in enumerate(argv):
        if arg == "--port" and index + 1 < len(argv):
            return int(argv[index + 1])
    raise SystemExit("--port is required")


class _SharedPortServer(HTTPServer):
    allow_reuse_port = True


if __name__ == "__main__":
    server = _SharedPortServer(("127.0.0.1", _port_from_argv(sys.argv)), _Handler)
    server.rank_pooling = "rank" in sys.argv
    server.serve_forever()
