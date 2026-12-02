import io
import json
import time
import unittest

from eval_runner import Decision, Transition, run_episode


class EvalTimingTest(unittest.TestCase):
    def test_route_timing_excludes_simulation(self):
        # Inject known durations without depending on the machine's wall-clock jitter.
        now = [0]

        def advance(ms):
            now[0] += ms * 1_000_000

        def reset():
            advance(120)
            return 0

        def decide(index):
            if index == 0:
                advance(20)
                return Decision(1, "student", ("student",), True)
            advance(95)
            return Decision(2, "teacher", ("student", "teacher"), False)

        def step(command):
            advance(500)
            return Transition(command, command == 2, command == 2, 7)

        log = io.StringIO()
        run_episode(reset, decide, step, metadata={"backend": "test", "start": 3},
                    max_commands=3, output=log, clock=lambda: now[0])
        record = json.loads(log.getvalue())
        moves = record["commands"]
        self.assertEqual(record["status"], "success")
        self.assertEqual(record["elapsed_ms"], 1_235)
        self.assertEqual([m["latency_ms"] for m in moves], [20, 95])
        self.assertEqual([m["simulator_ms"] for m in moves], [500, 500])
        self.assertEqual([m["executed_by"] for m in moves], ["student", "teacher"])
        self.assertEqual(moves[1]["policies_invoked"], ["student", "teacher"])
        self.assertTrue(moves[0]["teacher_label_requested"])
        self.assertEqual(record["start"], 3)

    def test_measured_clock_and_truncation(self):
        def decide(_):
            time.sleep(.015)
            return Decision(0, "student", ("student",))

        def step(_):
            time.sleep(.040)
            return Transition(None, False, False, 1)

        record = run_episode(lambda: None, decide, step, metadata={"backend": "test"},
                             max_commands=1, output=io.StringIO())
        move = record["commands"][0]
        self.assertGreaterEqual(move["latency_ms"], 14)
        self.assertGreaterEqual(move["simulator_ms"], 39)
        self.assertEqual(move["latency_ms"], (move["command_ns"]-move["observation_ns"])/1e6)
        self.assertEqual(record["status"], "command_limit")

    def test_error_retains_completed_commands(self):
        def decide(index):
            if index == 1:
                raise ValueError("malformed command")
            return Decision(1, "teacher", ("teacher",))

        log = io.StringIO()
        with self.assertRaisesRegex(ValueError, "malformed command"):
            run_episode(lambda: 0, decide, lambda i: Transition(i, False, False, 1),
                        metadata={"backend": "test"}, max_commands=2, output=log)
        record = json.loads(log.getvalue())
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["error"]["phase"], "decision")
        self.assertEqual(len(record["commands"]), 1)


if __name__ == "__main__":
    unittest.main()
