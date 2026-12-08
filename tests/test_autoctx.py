"""End-to-end tests: autoctx.py in front of tests/fake_llama_server.py (no model, no GPU needed).

    python -m unittest discover -s tests -v

Sizes: 1k, 4k and 16k "tokens" (the fake counts one per word), room for the answer 100, back to 1k after 6 s.
The tests run in order and share one autoctx process.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class AutoCtxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="autoctx-test-"))
        cls.port, sport = free_port(), free_port()
        cfg = {
            "listen": "127.0.0.1:%d" % cls.port,
            "server": {"exe": sys.executable, "args": [str(ROOT / "tests" / "fake_llama_server.py")], "port": sport},
            "tiers": [{"name": "1k", "ctx": 1000}, {"name": "4k", "ctx": 4000}, {"name": "16k", "ctx": 16000}],
            "answer_room": 100, "min_answer_room": 50, "max_answer_room": 200,
            "shrink_after_minutes": 0.1, "shrink_check_seconds": 0.5, "ready_timeout_seconds": 30,
        }
        cls.cfg = cls.dir / "autoctx.json"
        cls.cfg.write_text(json.dumps(cfg), encoding="utf-8")
        cls.proc = subprocess.Popen([sys.executable, str(ROOT / "autoctx.py"), str(cls.cfg)],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        end = time.time() + 60
        while time.time() < end:
            try:
                if cls.status()["running"] == "1k":
                    return
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError("autoctx didn't come up; see %s" % (cls.dir / "autoctx.log"))

    @classmethod
    def tearDownClass(cls):
        pid = None
        try:
            pid = cls.status()["server_pid"]
        except Exception:
            pass
        cls.proc.terminate()
        cls.proc.wait(30)
        if pid:  # a hard stop of autoctx (terminate on Windows) can't clean up its child
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
                else:
                    os.kill(pid, 15)
            except Exception:
                pass

    @classmethod
    def status(cls):
        with urllib.request.urlopen("http://127.0.0.1:%d/autoctx" % cls.port, timeout=10) as r:
            return json.load(r)

    def chat(self, text, stream=False, max_tokens=None):
        body = {"model": "fake", "messages": [{"role": "user", "content": text}]}
        if stream:
            body["stream"] = True
        if max_tokens:
            body["max_tokens"] = max_tokens
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % self.port,
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8")

    @staticmethod
    def answer(out):
        return json.loads(out)["choices"][0]["message"]["content"]

    def wait_for(self, size, secs=30):
        end = time.time() + secs
        while time.time() < end:
            st = self.status()
            if st["running"] == size and not st["switching"]:
                return True
            time.sleep(0.3)
        return False

    def test_1_small_request_stays_small(self):
        code, out = self.chat("word " * 100)
        self.assertEqual(code, 200)
        self.assertEqual(self.answer(out), "ctx=1000 prompt=100")
        self.assertEqual(self.status()["running"], "1k")

    def test_2_long_request_moves_up_before_it_is_sent(self):
        code, out = self.chat("word " * 2000)
        self.assertEqual(code, 200, out)
        self.assertEqual(self.answer(out), "ctx=4000 prompt=2000")
        st = self.status()
        self.assertEqual(st["running"], "4k")
        self.assertIn("conversation needs 2100 tokens", st["last_switch"]["why"])

    def test_3_streaming_passes_through_and_big_size_serves_small_requests(self):
        code, out = self.chat("word " * 10, stream=True)
        self.assertEqual(code, 200)
        text = "".join(json.loads(line[6:])["choices"][0]["delta"]["content"] for line in out.splitlines()
                       if line.startswith("data: ") and line[6:] != "[DONE]")
        self.assertEqual(text.strip(), "ctx=4000 prompt=10")
        self.assertIn("data: [DONE]", out)

    def test_4_unneeded_big_size_drops_back(self):
        self.assertTrue(self.wait_for("1k"), self.status())
        self.assertIn("nothing has needed 4k", self.status()["last_switch"]["why"])

    def test_5_guess_too_low_then_server_says_too_long_then_retry(self):
        # "a a a ..." is 2 bytes a token, so the bytes/3 guess (800 + 100) says it fits in 1k; the server refuses it
        code, out = self.chat("a " * 1200)
        self.assertEqual(code, 200, out)
        self.assertEqual(self.answer(out), "ctx=4000 prompt=1200")
        self.assertIn("too long for 1k", self.status()["last_switch"]["why"])

    def test_6_too_long_for_every_size_gives_a_clear_error(self):
        code, out = self.chat("word " * 20000)
        self.assertEqual(code, 400)
        err = json.loads(out)["error"]
        self.assertEqual(err["type"], "exceed_context_size_error")
        self.assertIn("too long even for the biggest size (16000)", err["message"])

    def test_7_other_endpoints_pass_through(self):
        with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % self.port, timeout=30) as r:
            self.assertEqual(json.load(r)["data"][0]["id"], "fake")


if __name__ == "__main__":
    unittest.main(verbosity=2)
