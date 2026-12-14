import json, http.server
CARD = {"items": [{"at": "00:00", "names_as_said": ["X"], "people": ["Test Person"], "organisations": [], "places": ["Delhi"],
                   "about": "A test story.", "keywords": ["test"]}, {"at": "02:00", "ad": True}]}
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        b = json.dumps({"choices": [{"message": {"content": json.dumps(CARD)}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("127.0.0.1", 11499), H).serve_forever()
