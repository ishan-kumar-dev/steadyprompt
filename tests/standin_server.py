"""A stand-in for the Claude API, for trying the example suite without a key.

It answers correctly only when the prompt asks for JSON.
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8931


class Handler(BaseHTTPRequestHandler):
    def _send(self, body: object) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._send({"status": "ready"})

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        prompt = request["messages"][0]["content"]
        words = {"charged": "billing", "parcel": "delivery"}
        category = next((c for word, c in words.items() if word in prompt), "account")
        text = f"That sounds like {category}!"
        if "JSON" in prompt:
            text = json.dumps({"category": category})
        self._send(
            {
                "id": "msg_standin",
                "type": "message",
                "role": "assistant",
                "model": request["model"],
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 70, "output_tokens": 15},
            }
        )

    def log_message(self, *_: object) -> None:
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
