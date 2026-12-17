"""A tiny fake LLM server (OpenAI chat-completions and Anthropic messages formats).

For pipeline tests only: it returns canned answers, so numbers produced with it
mean nothing and must never be reported.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

CANNED_FUZZY = [
    # fenced JSON, one valid rule, one invalid term
    '```json\n{"rules": [{"if": [{"feature": "temperature", "term": "HIGH"}, {"feature": "vibration", "term": "HIGH"}],'
    ' "then": "fault", "why": "hot and shaking bearings fail"},'
    ' {"if": [{"feature": "load", "term": "VERY_HIGH"}], "then": "fault", "why": "bad term"}]}\n```',
    # not JSON at all -> triggers the repair round
    "I think pressure matters most.",
    '{"rules": [{"if": [{"feature": "pressure", "term": "LOW"}, {"feature": "load", "term": "HIGH"}],'
    ' "then": "fault", "why": "low lubricant pressure under high load"}]}',
    '{"rules": [{"if": [{"feature": "temperature", "term": "HIGH"}, {"feature": "humidity", "term": "HIGH"}],'
    ' "then": "fault", "why": "a second condition that should be pruned"}]}',
]
CANNED_CRISP = [
    '{"rules": [{"if": [{"feature": "temperature", "op": ">", "value": 85}, {"feature": "vibration", "op": ">", "value": 6}],'
    ' "then": "fault", "why": "hot and shaking"}]}',
    '{"rules": [{"if": [{"feature": "pressure", "op": "<", "value": 3}, {"feature": "load", "op": ">", "value": 75}],'
    ' "then": "fault", "why": "low pressure, high load"}]}',
]


class _State:
    hits = 0
    paths = []


def _answer(body: dict) -> str:
    text = json.dumps(body)
    canned = CANNED_CRISP if "<op>" in text else CANNED_FUZZY
    i = _State.hits
    _State.hits += 1
    return canned[i % len(canned)]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        _State.paths.append(self.path)
        auth = (self.headers.get("authorization") or "") + (self.headers.get("x-api-key") or "")
        if "bad" in auth:
            data = json.dumps({"type": "error", "error": {"type": "authentication_error",
                                                          "message": "Invalid bearer token"}}).encode()
            self.send_response(401)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        content = _answer(body)
        cut = (body.get("max_tokens") or body.get("max_completion_tokens") or 10**6) < 50   # simulate a cut-off answer
        if self.path.endswith("/chat/completions"):
            resp = {"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model", "fake"),
                    "choices": [{"index": 0, "finish_reason": "length" if cut else "stop",
                                 "message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}}
        elif self.path.endswith("/messages"):
            resp = {"id": "x", "type": "message", "role": "assistant", "model": body.get("model", "fake"),
                    "content": [{"type": "text", "text": content}], "stop_reason": "max_tokens" if cut else "end_turn",
                    "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 100}}
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start(port=0):
    srv = HTTPServer(("127.0.0.1", port), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


if __name__ == "__main__":
    srv, url = start(8765)
    print(f"fake LLM server on {url} (Ctrl+C to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        srv.shutdown()
