"""Máy chủ web cho ứng dụng K-Graph: chatbot hỏi đáp GraphRAG + dashboard phân tích mạng + chân dung nút.

  python app/server.py      -> http://localhost:8501
Yêu cầu: Neo4j đang chạy (đã nạp đồ thị bằng src/load_neo4j.py) và Ollama đã có mô hình qwen2.5:7b.
"""
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from graphrag import GRAPH_DIR, GraphRAG

STATIC = Path(__file__).resolve().parent / "static"
FIGS = GRAPH_DIR / "sna" / "figures"
rag = GraphRAG()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _file(self, base, rel):
        p = (base / rel).resolve()
        if not str(p).startswith(str(base.resolve())) or not p.is_file():
            return self._send(404, {"error": "not found"})
        self._send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")

    def do_GET(self):
        u = urlparse(self.path)
        qs = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif u.path.startswith("/static/"):
                self._file(STATIC, u.path[len("/static/"):])
            elif u.path.startswith("/figures/"):
                self._file(FIGS, u.path[len("/figures/"):])
            elif u.path == "/api/overview":
                self._send(200, rag.overview())
            elif u.path == "/api/sna":
                self._send(200, rag.sna)
            elif u.path == "/api/search":
                self._send(200, rag.search(qs.get("q", "")))
            elif u.path == "/api/node":
                self._send(200, rag.portrait(qs.get("id", "")))
            else:
                self._send(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": str(e)})

    def do_POST(self):
        if self.path != "/api/ask":
            return self._send(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        q = (body.get("question") or "").strip()
        if not q:
            return self._send(400, {"error": "Câu hỏi trống"})
        try:
            self._send(200, rag.ask(q, mode=body.get("mode", "graphrag")))
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": str(e)})

    def log_message(self, fmt, *args):
        print("[k-graph]", fmt % args)


if __name__ == "__main__":
    print("K-Graph: http://localhost:8501")
    ThreadingHTTPServer(("127.0.0.1", 8501), Handler).serve_forever()
