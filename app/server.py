"""Máy chủ web cho chatbot hỏi đáp GraphRAG.

  ../.venv/bin/python app/server.py      -> http://localhost:8501
Yêu cầu: Neo4j đang chạy (đã nạp đồ thị) và Ollama đã tải mô hình qwen2.5:7b.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from graphrag import GraphRAG

STATIC = Path(__file__).resolve().parent / "static"
rag = GraphRAG()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/overview":
            self._send(200, rag.overview())
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/ask":
            return self._send(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        q = (body.get("question") or "").strip()
        if not q:
            return self._send(400, {"error": "Câu hỏi trống"})
        try:
            self._send(200, rag.ask(q))
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": str(e)})

    def log_message(self, fmt, *args):
        print("[chatbot]", fmt % args)


if __name__ == "__main__":
    print("Chatbot GraphRAG: http://localhost:8501")
    ThreadingHTTPServer(("127.0.0.1", 8501), Handler).serve_forever()
