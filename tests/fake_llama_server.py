"""A stand-in for llama-server, for the tests: no model, no GPU. It takes the same -c/--host/--port arguments, counts
one token per word, and refuses a prompt longer than its context the way llama-server does (HTTP 400,
exceed_context_size_error). Answers say which context size served them: "ctx=4000 prompt=2000"."""
import json
import os
import sys
import time
import http.server

args = sys.argv[1:]
CTX = int(args[args.index("-c") + 1])
HOST = args[args.index("--host") + 1]
PORT = int(args[args.index("--port") + 1])
LOAD = float(os.environ.get("FAKE_LOAD_SECONDS", "0.3"))
STARTED = time.time()


def prompt_of(body):
    out = []
    for m in body.get("messages") or []:
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
        out.append(str(c or ""))
    return "\n".join(out)


def ntok(text):
    return len(text.split())


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            ok = time.time() - STARTED > LOAD
            return self._json(200 if ok else 503, {"status": "ok" if ok else "loading"})
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": "fake", "object": "model"}]})
        self._json(404, {"error": {"code": 404, "message": "not found"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/apply-template":
            return self._json(200, {"prompt": prompt_of(body)})
        if self.path == "/tokenize":
            return self._json(200, {"tokens": list(range(ntok(body.get("content", ""))))})
        if self.path == "/v1/chat/completions":
            n = ntok(prompt_of(body))
            if n > CTX:
                return self._json(400, {"error": {
                    "code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": n, "n_ctx": CTX,
                    "message": "request (%d tokens) exceeds the available context size (%d tokens), try increasing it"
                               % (n, CTX)}})
            text = "ctx=%d prompt=%d" % (CTX, n)
            if not body.get("stream"):
                return self._json(200, {"object": "chat.completion", "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": n, "completion_tokens": 2}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for w in text.split(" "):
                ev = "data: %s\n\n" % json.dumps({"choices": [{"index": 0, "delta": {"content": w + " "}}]})
                self.wfile.write(b"%x\r\n%s\r\n" % (len(ev.encode()), ev.encode()))
                self.wfile.flush()
                time.sleep(0.05)
            end = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(end), end))
            self.wfile.flush()
            return
        self._json(404, {"error": {"code": 404, "message": "not found"}})


if __name__ == "__main__":
    http.server.ThreadingHTTPServer((HOST, PORT), H).serve_forever()
