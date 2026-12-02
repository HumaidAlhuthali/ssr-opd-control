import http.server
import json
import threading
import unittest
from pathlib import Path

import numpy as np
from served_policy import ServedPolicy


class ServedPolicyTest(unittest.TestCase):
    def test_request_history_accounting_and_invalid_response(self):
        try:
            import pear.agent_loop.protocol
        except ImportError:
            self.skipTest(
                "add upstream PEAR to PYTHONPATH to exercise the served-model adapter"
            )
        received = []
        action = {
            "arm": dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), 0.0),
            "gripper": {"width": 0.0},
        }

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(
                    json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                )
                answer = (
                    ("test\n```json\n" + json.dumps(action) + "\n```")
                    if len(received) < 3
                    else "malformed"
                )
                data = json.dumps(
                    {"choices": [{"message": {"content": answer}}]}
                ).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                src = Path(pear.agent_loop.protocol.__file__).resolve().parents[2]
                policy = ServedPolicy(
                    "pick the soup",
                    endpoint=f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                    model="test",
                    actor="teacher",
                    pear_source=src,
                )
                obs = {
                    "state": action,
                    "agentview": np.zeros((4, 4, 3), np.uint8),
                    "wrist": np.zeros((4, 4, 3), np.uint8),
                }
                self.assertEqual(policy(obs).command, action)
                self.assertEqual(policy(obs).executed_by, "teacher")
                self.assertEqual([len(req["messages"]) for req in received], [2, 4])
                self.assertEqual(
                    received[0]["messages"][1]["content"][1]["text"], "[agentview]"
                )
                self.assertIn("pick the soup", received[0]["messages"][0]["content"])
                policy.begin_episode()
                with self.assertRaisesRegex(ValueError, "no fenced"):
                    policy(obs)
                self.assertEqual(len(received[-1]["messages"]), 2)
                self.assertEqual(policy.accounting()["teacher_queries"], 3)
            finally:
                server.shutdown()
                worker.join()
