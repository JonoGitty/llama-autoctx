#!/usr/bin/env python3
"""llama-autoctx: grow llama.cpp's context only when a chat needs it.

A small OpenAI-compatible proxy that owns one llama-server process. It starts the server at the smallest context
size in the config. Before each chat request it works out how many tokens the conversation needs, plus room for the
answer. If the running size is too small, it waits for requests in flight to finish, restarts llama-server at the
smallest size that fits, and then passes the request on. If llama-server still says the request is too long, it moves
up one size and retries. A bigger size that no request has needed for a while drops back to the smallest.

    python autoctx.py autoctx.json                  run it (Ctrl+C stops it and its llama-server)
    python autoctx.py autoctx.json --print-commands show the llama-server command for each size

Status: GET /autoctx on the proxy. Stdlib only, Python 3.8+. See README.md.
"""
import argparse
import http.client
import http.server
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding",
       "upgrade", "host", "content-length", "server", "date"}
CHAT_PATHS = ("/chat/completions",)


class Config:
    def __init__(self, path):
        path = Path(path).resolve()
        raw = json.loads(path.read_text(encoding="utf-8"))
        base = path.parent
        host, port = raw.get("listen", "127.0.0.1:8090").rsplit(":", 1)
        self.listen = (host, int(port))
        srv = raw["server"]
        self.exe = srv["exe"]
        self.server_args = [str(a) for a in srv.get("args", [])]
        self.host = srv.get("host", "127.0.0.1")
        self.port = int(srv.get("port", 8091))
        self.tiers = sorted((dict(t) for t in raw["tiers"]), key=lambda t: int(t["ctx"]))
        if not self.tiers:
            raise ValueError("the config needs at least one entry in tiers")
        for t in self.tiers:
            t["ctx"] = int(t["ctx"])
            t.setdefault("name", "%dk" % (t["ctx"] // 1024))
        self.shrink_after = float(raw.get("shrink_after_minutes", 30)) * 60
        self.shrink_check = float(raw.get("shrink_check_seconds", 60))
        self.answer_room = int(raw.get("answer_room", 8192))           # when a request doesn't say max_tokens
        self.min_answer_room = int(raw.get("min_answer_room", 1024))
        self.max_answer_room = int(raw.get("max_answer_room", 32768))
        self.bytes_per_token = float(raw.get("bytes_per_token_guess", 3))  # low on purpose: the guess runs high
        self.image_tokens = int(raw.get("image_tokens", 1600))
        self.ready_timeout = float(raw.get("ready_timeout_seconds", 600))
        self.idle_wait = float(raw.get("idle_wait_seconds", 900))
        self.log = base / raw.get("log", "autoctx.log")
        self.server_log = base / raw.get("server_log", "llama-server.log")

    def command(self, i):
        t = self.tiers[i]
        return ([self.exe] + self.server_args + ["-c", str(t["ctx"]), "--host", self.host, "--port", str(self.port)]
                + [str(a) for a in t.get("args", [])])


class LlamaServer:
    """The one llama-server process, restarted with a different context size when asked."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.proc = None
        self.tier = None
        self.base = "http://%s:%d" % (cfg.host, cfg.port)

    def healthy(self, timeout=3):
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, i):
        """Stop the running server and start size i. True once it answers /health."""
        self.stop()
        out = open(self.cfg.server_log, "ab")
        kw = {"creationflags": 0x08000000} if os.name == "nt" else {}  # Windows: no console window
        try:
            self.proc = subprocess.Popen(self.cfg.command(i), stdin=subprocess.DEVNULL, stdout=out,
                                         stderr=subprocess.STDOUT, **kw)
        finally:
            out.close()
        self.tier = i
        end = time.time() + self.cfg.ready_timeout
        while time.time() < end:
            if self.proc.poll() is not None:
                self.proc, self.tier = None, None
                return False
            if self.healthy():
                return True
            time.sleep(0.5)
        self.stop()
        return False

    def stop(self):
        p, self.proc, self.tier = self.proc, None, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(10)


class AutoCtx:
    def __init__(self, cfg):
        self.cfg = cfg
        self.server = LlamaServer(cfg)
        self.cond = threading.Condition()
        self.switching = False
        self.inflight = 0
        self.requests = 0
        self.started = time.time()
        self.last_need = {}      # size index -> when a request last needed at least that size
        self.last_switch = None

    # -- bookkeeping ----------------------------------------------------------------------------------------------
    def log(self, msg):
        line = "%s  %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        try:
            with open(self.cfg.log, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass
        print(line, flush=True)

    def name(self, i):
        return "(nothing)" if i is None else self.cfg.tiers[i]["name"]

    def ctx(self, i):
        return self.cfg.tiers[i]["ctx"]

    def pick(self, need):
        """The smallest size that holds `need` tokens (the biggest if none does)."""
        for i, t in enumerate(self.cfg.tiers):
            if need <= t["ctx"]:
                return i
        return len(self.cfg.tiers) - 1

    def current(self):
        return self.server.tier if self.server.alive() else None

    def note_need(self, i):
        now = time.time()
        with self.cond:
            for j in range(i + 1):
                self.last_need[j] = now

    def status(self):
        with self.cond:
            cur = self.current()
            return {"running": self.name(cur), "ctx": None if cur is None else self.ctx(cur),
                    "server_pid": self.server.proc.pid if self.server.alive() else None,
                    "sizes": [[t["name"], t["ctx"]] for t in self.cfg.tiers],
                    "shrink_after_min": self.cfg.shrink_after / 60, "switching": self.switching,
                    "inflight": self.inflight, "requests": self.requests, "last_switch": self.last_switch,
                    "last_need_min_ago": {self.name(k): round((time.time() - v) / 60, 1)
                                          for k, v in self.last_need.items()}}

    # -- switching ------------------------------------------------------------------------------------------------
    def switch_to(self, i, why, down=False):
        """Make the server size i (going up: at least size i). Waits for requests in flight to finish first; a move
        down only happens if nothing is in flight. If size i won't start, tries the sizes below it."""
        with self.cond:
            while self.switching:
                self.cond.wait()
            cur = self.current()
            if cur is not None and (cur == i or (not down and cur > i)):
                return True
            if down and self.inflight:
                return False
            self.switching = True
            end = time.time() + self.cfg.idle_wait
            while self.inflight > 0 and time.time() < end:
                self.cond.wait(1)
            if self.inflight:
                self.log("still %d request(s) in flight after %.0f s; switching anyway" % (self.inflight,
                                                                                        self.cfg.idle_wait))
        try:
            self.log("switching %s -> %s: %s" % (self.name(cur), self.name(i), why))
            t0 = time.time()
            j, ok = i, self.server.start(i)
            while not ok and j > 0:
                self.log("  %s didn't start (see %s); trying %s" % (self.name(j), self.cfg.server_log,
                                                                    self.name(j - 1)))
                j -= 1
                ok = self.server.start(j)
            self.log("  %s in %.0f s" % ("ready" if ok else "FAILED: nothing is running", time.time() - t0))
            with self.cond:
                self.last_switch = {"to": self.name(j if ok else None), "why": why, "secs": round(time.time() - t0),
                                    "at": time.strftime("%H:%M:%S")}
            return ok and j == i
        finally:
            with self.cond:
                self.switching = False
                self.cond.notify_all()

    # -- sizing a request -----------------------------------------------------------------------------------------
    def answer_room(self, body):
        r = body.get("max_tokens") or body.get("max_completion_tokens") or self.cfg.answer_room
        try:
            r = int(r)
        except (TypeError, ValueError):
            r = self.cfg.answer_room
        return max(self.cfg.min_answer_room, min(r, self.cfg.max_answer_room))

    def images(self, body):
        n = 0
        for m in body.get("messages") or []:
            c = m.get("content")
            if isinstance(c, list):
                n += sum(1 for p in c if isinstance(p, dict) and p.get("type") in ("image_url", "input_image", "image"))
        return n * self.cfg.image_tokens

    def post_json(self, path, body, timeout=600):
        req = urllib.request.Request(self.server.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def exact_tokens(self, body):
        """Prompt tokens as llama-server will count them: its own chat template, then its own tokenizer."""
        b = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
        prompt = self.post_json("/apply-template", b)["prompt"]
        return len(self.post_json("/tokenize", {"content": prompt})["tokens"])

    def plan(self, body, raw_len):
        """Before a chat request goes on: make sure the server is big enough for it."""
        room, imgs = self.answer_room(body), self.images(body)
        guess = int(raw_len / self.cfg.bytes_per_token) + room + imgs
        cur = self.current()
        if cur is None:
            self.switch_to(self.pick(guess), "nothing running; about %d tokens" % guess)
            cur = self.current()
            if cur is None:
                return
        if guess <= self.ctx(cur):
            self.note_need(min(self.pick(guess), cur))
            return
        try:
            need = self.exact_tokens(body) + room + imgs
        except Exception as e:
            self.log("couldn't count tokens (%s: %s); going by size: about %d" % (type(e).__name__, e, guess))
            need = guess
        i = self.pick(need)
        self.note_need(i)
        if need > self.ctx(cur):
            if i <= cur:
                self.log("needs %d tokens, more than the biggest size (%s): passing it on as it is"
                         % (need, self.name(cur)))
                return
            self.switch_to(i, "conversation needs %d tokens (%d of them room for the answer) > %d"
                           % (need, room, self.ctx(cur)))
            self.note_need(i)  # again: the switch itself can take minutes

    def shrinker(self):
        """Drop a big size back to the smallest once nothing has needed it for shrink_after."""
        while True:
            time.sleep(self.cfg.shrink_check)
            try:
                cur = self.current()
                if not cur:  # None, or already the smallest
                    continue
                last = self.last_need.get(cur, self.started)
                if time.time() - last < self.cfg.shrink_after:
                    continue
                self.switch_to(0, "nothing has needed %s for %.0f min" % (self.name(cur), (time.time() - last) / 60),
                               down=True)
            except Exception as e:
                self.log("shrinker: %s: %s" % (type(e).__name__, e))


def too_long(data):
    """n_prompt_tokens if this is llama-server's 'request exceeds the available context size' error, else None."""
    try:
        err = json.loads(data.decode("utf-8")).get("error") or {}
    except Exception:
        return None
    if err.get("type") == "exceed_context_size_error" or "context size" in str(err.get("message", "")):
        return int(err.get("n_prompt_tokens") or 0)
    return None


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    @property
    def app(self):
        return self.server.app

    def do_GET(self):
        if self.path.rstrip("/") == "/autoctx":
            return self._send(200, [("Content-Type", "application/json")],
                              json.dumps(self.app.status(), indent=1).encode())
        self._proxy(None)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self._proxy(self.rfile.read(n) if n else b"")

    do_PUT = do_DELETE = do_PATCH = do_POST

    def do_OPTIONS(self):
        self._proxy(None)

    def _send(self, status, headers, data):
        try:
            self.send_response(status)
            for k, v in headers:
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _error(self, status, msg, kind="autoctx_error"):
        self._send(status, [("Content-Type", "application/json")],
                   json.dumps({"error": {"code": status, "type": kind, "message": msg}}).encode())

    def _proxy(self, raw):
        app = self.app
        chat = self.command == "POST" and self.path.split("?", 1)[0].rstrip("/").endswith(CHAT_PATHS)
        body = None
        with app.cond:
            app.requests += 1
        try:
            if chat:
                body = json.loads(raw.decode("utf-8"))
                app.plan(body, len(raw))
            elif app.current() is None:
                app.switch_to(0, "nothing running")
        except Exception as e:
            app.log("planning failed (%s: %s); passing the request on as it is" % (type(e).__name__, e))
        for attempt in range(3):
            res = self._forward(raw, chat, retry_ok=attempt < 2)
            if res is None:
                return
            kind, n = res
            if kind == "down":  # the server went away (crashed?): start one and try again
                app.switch_to(app.pick(len(raw or b"") // 3 + (app.answer_room(body) if body else 0)),
                              "server not answering")
                continue
            cur = app.current()
            need = n + (app.answer_room(body) if body else 0)
            i = app.pick(need)
            if cur is not None and i <= cur:
                i = cur + 1
            if i >= len(app.cfg.tiers):
                return self._error(400, "This conversation (%d tokens) is too long even for the biggest size (%d). "
                                        "Shorten or compact it, or start a new one."
                                   % (n, app.ctx(len(app.cfg.tiers) - 1)), "exceed_context_size_error")
            app.note_need(i)
            app.switch_to(i, "llama-server said the request (%d tokens) is too long for %s" % (n, app.name(cur)))
            app.note_need(i)

    def _forward(self, raw, chat, retry_ok):
        """Pass the request on and stream the answer back. Returns None when done, or ("down", 0) /
        ("too_long", n_prompt_tokens) when nothing has been sent back yet and it is worth trying again."""
        app = self.app
        with app.cond:
            while app.switching:
                app.cond.wait()
            app.inflight += 1
        up = http.client.HTTPConnection(app.cfg.host, app.cfg.port, timeout=7200)
        try:
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            if raw is not None:
                headers["Content-Length"] = str(len(raw))
            try:
                up.request(self.command, self.path, body=raw, headers=headers)
                r = up.getresponse()
            except (ConnectionRefusedError, ConnectionResetError, http.client.RemoteDisconnected, OSError) as e:
                if retry_ok:
                    return ("down", 0)
                return self._error(502, "llama-server isn't answering: %s" % e)
            if chat and r.status == 400:
                data = r.read()
                n = too_long(data)
                if n is not None and retry_ok:
                    return ("too_long", n)
                return self._send(r.status, r.getheaders(), data)
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            length = r.getheader("Content-Length")
            chunked = length is None
            self.send_header("Transfer-Encoding" if chunked else "Content-Length", "chunked" if chunked else length)
            self.end_headers()
            while True:
                piece = r.read1(65536) if chunked else r.read(65536)
                if not piece:
                    break
                self.wfile.write((b"%x\r\n" % len(piece)) + piece + b"\r\n" if chunked else piece)
                self.wfile.flush()
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            return None
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            return None  # the client hung up; closing our side lets llama-server stop too
        finally:
            up.close()
            with app.cond:
                app.inflight -= 1
                app.cond.notify_all()


class ProxyServer(http.server.ThreadingHTTPServer):
    daemon_threads = True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Grow llama.cpp's context only when a chat needs it.")
    ap.add_argument("config", help="path to the JSON config (see autoctx.example.json)")
    ap.add_argument("--print-commands", action="store_true", help="show the llama-server command for each size")
    a = ap.parse_args(argv)
    cfg = Config(a.config)
    if a.print_commands:
        for i, t in enumerate(cfg.tiers):
            print("%s:\n  %s" % (t["name"], " ".join('"%s"' % x if " " in x else x for x in cfg.command(i))))
        return 0
    app = AutoCtx(cfg)
    if app.server.healthy():
        app.log("something already answers on %s; stop it first (autoctx starts its own llama-server)" % app.server.base)
        return 1
    srv = ProxyServer(cfg.listen, Handler)
    srv.app = app
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    app.log("autoctx on http://%s:%d -> llama-server on %s; sizes %s; back to %s after %.0f min unneeded"
            % (cfg.listen[0], cfg.listen[1], app.server.base, ", ".join(t["name"] for t in cfg.tiers),
               cfg.tiers[0]["name"], cfg.shrink_after / 60))
    try:
        app.switch_to(0, "starting up")
        threading.Thread(target=app.shrinker, daemon=True).start()
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.log("stopping")
        app.server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
