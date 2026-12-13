import json
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import core_client


class _CoreHandler(BaseHTTPRequestHandler):
    """Fake Atlas core: replies with whatever the test scripted."""

    def do_POST(self):
        self.server.requests.append(
            (self.path, self.headers.get("Authorization"), json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        )
        self._reply()

    def do_GET(self):
        self.server.requests.append((self.path, self.headers.get("Authorization"), None))
        self._reply()

    def _reply(self):
        delay, status, body = self.server.reply
        time.sleep(delay)
        payload = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client already gave up, as the timeout tests intend

    def log_message(self, *args):
        pass


def unused_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class CallCoreTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _CoreHandler)
        self.server.daemon_threads = True
        self.server.requests = []
        self.server.reply = (0, 200, {"ok": True})
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.use_core(f"http://127.0.0.1:{self.server.server_address[1]}")
        patcher = patch.multiple(
            core_client,
            CORE_TOKEN="t" * 40,
            TIMEOUT_SECONDS=1.0,
            CONNECT_TIMEOUT_SECONDS=1.0,
            RETRY_SECONDS=30.0,
            _down_until=0.0,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def use_core(self, url):
        patcher = patch.object(core_client, "CORE_URL", url)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_sends_tool_call_with_bearer_token(self):
        self.server.reply = (0, 200, {"ok": True, "results": []})
        result = core_client.call_core("search_memory", {"query": "tea"})
        self.assertEqual(result, {"ok": True, "results": []})
        path, auth, body = self.server.requests[0]
        self.assertEqual(path, "/tool")
        self.assertEqual(auth, "Bearer " + "t" * 40)
        self.assertEqual(body, {"name": "search_memory", "arguments": {"query": "tea"}})

    def test_url_path_prefix_is_kept(self):
        self.use_core(f"http://127.0.0.1:{self.server.server_address[1]}/atlas")
        core_client.call_core("web_search", {"query": "x"})
        self.assertEqual(self.server.requests[0][0], "/atlas/tool")

    def test_tool_refusal_is_a_plain_error(self):
        self.server.reply = (0, 200, {"ok": False, "error": "Atlas will not persist credentials or secrets."})
        result = core_client.call_core("remember_memory", {"key": "a", "value": "b"})
        self.assertFalse(result["ok"])
        self.assertNotIn("core_unavailable", result)

    def test_server_error_means_unavailable(self):
        self.server.reply = (0, 500, {"error": "database is locked"})
        result = core_client.call_core("search_memory", {"query": "x"})
        self.assertTrue(result["core_unavailable"])
        self.assertEqual(result["error"], "database is locked")

    def test_rejected_token_means_unavailable(self):
        self.server.reply = (0, 401, {"error": "Unauthorized"})
        result = core_client.call_core("search_memory", {"query": "x"})
        self.assertTrue(result["core_unavailable"])
        self.assertTrue(result["auth_failed"])

    def test_other_client_errors_are_plain_errors(self):
        self.server.reply = (0, 404, {"error": "Unknown tool"})
        result = core_client.call_core("nope", {})
        self.assertFalse(result["core_unavailable"])
        self.assertEqual(result["error"], "Unknown tool")

    def test_garbage_response_means_unavailable(self):
        self.server.reply = (0, 200, b"<html>not the core</html>")
        self.assertTrue(core_client.call_core("web_search", {"query": "x"})["core_unavailable"])

    def test_slow_core_times_out_then_fails_fast(self):
        self.server.reply = (1.5, 200, {"ok": True})
        started = time.monotonic()
        first = core_client.call_core("web_search", {"query": "x"})
        self.assertTrue(first["core_unavailable"])
        self.assertLess(time.monotonic() - started, 1.4)

        started = time.monotonic()
        second = core_client.call_core("search_memory", {"query": "x"})
        self.assertTrue(second["core_unavailable"])
        self.assertIn("trying again", second["error"])
        self.assertLess(time.monotonic() - started, 0.05)
        self.assertEqual(len(self.server.requests), 1)

    def test_refused_connection_fails_fast_and_recovers_after_the_window(self):
        self.use_core(f"http://127.0.0.1:{unused_port()}")
        with patch.object(core_client, "RETRY_SECONDS", 0.2):
            self.assertTrue(core_client.call_core("search_memory", {"query": "x"})["core_unavailable"])
            self.assertIn("trying again", core_client.call_core("search_memory", {"query": "x"})["error"])
            time.sleep(0.25)
            self.use_core(f"http://127.0.0.1:{self.server.server_address[1]}")
            self.assertTrue(core_client.call_core("search_memory", {"query": "x"})["ok"])

    def test_connect_timeout_is_separate_from_read_timeout(self):
        seen = {}

        def no_answer(address, timeout=None, source_address=None, **kwargs):
            seen["timeout"] = timeout
            raise TimeoutError("timed out")

        with patch.object(core_client, "CONNECT_TIMEOUT_SECONDS", 0.3), patch(
            "socket.create_connection", no_answer
        ):
            result = core_client.call_core("search_memory", {"query": "x"})
        self.assertTrue(result["core_unavailable"])
        self.assertEqual(seen["timeout"], 0.3)

    def test_invalid_url_is_unavailable_not_a_crash(self):
        self.use_core("192.168.1.20:8766")
        self.assertTrue(core_client.call_core("search_memory", {"query": "x"})["core_unavailable"])

    def test_not_configured(self):
        self.use_core("")
        self.assertTrue(core_client.call_core("search_memory", {"query": "x"})["core_unavailable"])

    def test_health(self):
        self.server.reply = (0, 200, {"status": "ok"})
        self.assertEqual(core_client.health(), {"ok": True, "response": {"status": "ok"}})
        self.assertEqual(self.server.requests[0][0], "/health")


class MigrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "memory.json"
        self.path.write_text(json.dumps({"coffee": "oat flat white", "garage passcode": "1234", "city": "Boston"}))
        patcher = patch.multiple(core_client, CORE_URL="http://core", CORE_TOKEN="t" * 40)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_with(self, responder):
        sent = []

        def fake_call_core(name, arguments):
            sent.append(arguments["key"])
            return responder(arguments["key"])

        with patch.object(core_client, "call_core", fake_call_core):
            return core_client.migrate_local_json(self.path), sent

    def test_refused_entry_is_skipped_and_migration_completes(self):
        def responder(key):
            if "passcode" in key:
                return {"ok": False, "error": "Atlas will not persist credentials or secrets."}
            return {"ok": True}

        result, sent = self.run_with(responder)
        self.assertTrue(result["migrated"])
        self.assertEqual(result["refused"], ["garage passcode"])
        self.assertTrue(self.path.with_name("memory.json.migrated").exists())
        self.assertTrue(self.path.with_name("memory.json.legacy").exists())
        self.assertFalse(self.path.with_name("memory.json.progress").exists())

        # A restart never re-sends anything.
        _, sent_again = self.run_with(responder)
        self.assertEqual(sent_again, [])

    def test_restart_resumes_without_resending_keys_the_core_has(self):
        def core_drops_after_first(key):
            return {"ok": True} if key == "coffee" else {"ok": False, "core_unavailable": True}

        result, sent = self.run_with(core_drops_after_first)
        self.assertTrue(result["deferred"])
        self.assertEqual(sent, ["coffee", "garage passcode"])
        self.assertFalse(self.path.with_name("memory.json.migrated").exists())

        result, sent = self.run_with(lambda key: {"ok": True})
        self.assertTrue(result["migrated"])
        self.assertEqual(sent, ["garage passcode", "city"])  # coffee is not overwritten again
        marker = json.loads(self.path.with_name("memory.json.migrated").read_text())
        self.assertEqual(marker["imported"], 3)


if __name__ == "__main__":
    unittest.main()
