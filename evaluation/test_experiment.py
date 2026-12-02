import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from analyze import summarize
from eval_runner import Decision, InvalidPolicyOutput, Transition
from experiment import (
    bind_protocol,
    digest,
    load_protocol,
    run_condition,
    run_scheduler,
)
from fixtures import generate, protocol
from pear_scores import summarize_scores
from repeat_check import compare as repeat_check
from replay import replay
from simulation import Simulation
from update_timing import UpdateTimer


class FakeSim:
    instruction = "pick up the soup"

    def __init__(self, *args):
        pass

    def reset(self, start):
        return start

    def view(self, obs):
        return obs

    def prepare(self, decision):
        return decision

    def step(self, cmd):
        return Transition(None, True, True, 1)

    def close(self):
        pass


class MeasuredAdapter:
    def __init__(self):
        self.calls = 0
        self.training = False
        self.seen = []

    def __call__(self, x):
        self.seen.append(x)
        self.calls += 1
        return Decision([0] * 7, "student", ("student",), False)

    def configure_replay(self, training_enabled, promote_updates):
        if promote_updates:
            raise AssertionError
        self.training = training_enabled

    def accounting(self):
        return {
            "teacher_queries": 0,
            "training_gpu_seconds": self.calls * 0.01 if self.training else 0,
        }

    def export_student(self, path):
        (path / "weights.txt").write_text(str(self.calls))

    def episode_profile(self):
        return {"student_action_ms": [1]}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        generate(self.root)
        self.p = protocol()

    def test_known_answers_and_uncertainty(self):
        s = summarize(self.root)
        self.assertEqual(s["interval_ms"], 10)
        h = s["conditions"]["handoff"]
        self.assertEqual(h["timing"]["late_fraction"], 1 / 8)
        self.assertEqual(h["teacher_actions"], 1)
        self.assertEqual(h["teacher_labels_requested"], 4)
        self.assertIsNone(h["accounting"]["teacher_queries"])
        self.assertIsNotNone(s["conditions"]["adaptive"]["wilson95"])
        self.assertEqual(s["conditions"]["adaptive"]["teacher_actions"], 0)
        a = s["scheduler_streams"]["adaptive"]
        self.assertEqual(
            a["accounting"], {"teacher_queries": 5, "training_gpu_seconds": 2}
        )
        self.assertIsNone(a["wilson95"])
        self.assertEqual(s["conditions"]["offline-4"]["attempts"], 4)
        self.assertEqual(s["conditions"]["offline-4"]["outcomes"]["invalid_action"], 1)
        self.assertEqual(s["learning_curves"]["opd"]["first_observed_target_labels"], 8)
        self.assertIsNone(
            s["learning_curves"]["offline"]["first_observed_target_labels"]
        )
        self.assertIn(
            0.25, [item["success_rate_difference"] for item in s["paired_comparisons"]]
        )
        self.assertEqual(s["validation_student_scores"]["offline-4"]["successes"], 1)

    def edit_group(self, name, transform):
        path = self.root / name
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        transform(rows)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_reject_contaminated_student(self):
        self.edit_group(
            "test-opd-8.jsonl",
            lambda rs: rs[0]["commands"][0].update(teacher_label_requested=True),
        )
        with self.assertRaisesRegex(ValueError, "unaided"):
            summarize(self.root)

    def test_reject_unmatched_start_or_protocol(self):
        self.edit_group("scheduler-fixed/stream-fixed.jsonl", lambda rs: rs.reverse())
        with self.assertRaisesRegex(ValueError, "starts"):
            summarize(self.root)
        self.p["test_starts"] = [0]
        path = self.root / "wrong.json"
        path.write_text(json.dumps(self.p))
        with self.assertRaisesRegex(ValueError, "disjoint"):
            load_protocol(path)
        with self.assertRaisesRegex(ValueError, "different protocol"):
            bind_protocol(self.root, self.p)

    def test_missing_checkpoint_and_exceeded_budget(self):
        (self.root / "test-opd-8.jsonl").unlink()
        self.edit_group(
            "scheduler-fixed/stream-fixed.jsonl",
            lambda rs: rs[0]["accounting"].update(teacher_queries=50),
        )
        s = summarize(self.root)
        self.assertEqual(s["missing_test_groups"], ["opd-8"])
        self.assertIsNone(s["learning_curves"]["opd"]["first_observed_target_labels"])
        self.assertEqual(
            s["scheduler_streams"]["fixed"]["budget_status"]["teacher_queries"],
            "exceeded",
        )
        self.assertTrue(any("missing" in pair for pair in s["paired_comparisons"]))

    def test_budget_configuration_must_match(self):
        self.p["conditions"][-1]["limits"]["training_gpu_seconds"] = 2
        path = self.root / "bad.json"
        path.write_text(json.dumps(self.p))
        with self.assertRaisesRegex(ValueError, "equal limits"):
            load_protocol(path)

    def test_underreported_teacher_counter(self):
        self.edit_group(
            "scheduler-adaptive/stream-adaptive.jsonl",
            lambda rs: rs[0]["accounting"].update(teacher_queries=0),
        )
        s = summarize(self.root)
        self.assertFalse(s["paired_comparisons"][0]["matched_budget_verified"])
        self.assertNotIn("exact_paired_p", s["paired_comparisons"][0])
        self.assertEqual(
            s["scheduler_streams"]["adaptive"]["budget_status"]["teacher_queries"],
            "inconsistent",
        )

    def test_recoverable_policy_output_and_retryable_infrastructure(self):
        for failure in (InvalidPolicyOutput("bad action"), ConnectionError("offline")):
            for role in ("student", "scheduler"):
                c = next(c for c in self.p["conditions"] if c["role"] == role)
                split = "stream" if role == "scheduler" else "test"
                first = self.p[split + "_starts"][0]

                class Faulty(MeasuredAdapter):
                    def __call__(self, obs):
                        if obs == first:
                            raise failure
                        return super().__call__(obs)

                out = self.root / (role + type(failure).__name__)
                with (
                    patch("experiment.Simulation", FakeSim),
                    patch("experiment.make_policy", lambda *args: Faulty()),
                ):
                    if isinstance(failure, InvalidPolicyOutput):
                        run_condition(self.p, c, split, out, 10.0)
                        rows = [
                            json.loads(x)
                            for x in (out / f"{split}-{c['id']}.jsonl")
                            .read_text()
                            .splitlines()
                        ]
                        self.assertEqual(
                            [r["status"] for r in rows],
                            ["invalid_action", "success", "success", "success"],
                        )
                    else:
                        with self.assertRaises(ConnectionError):
                            run_condition(self.p, c, split, out, 10.0)
                        self.assertFalse((out / f"{split}-{c['id']}.jsonl").exists())
                        self.assertTrue(
                            (out / f"{split}-{c['id']}.failed.jsonl").exists()
                        )

    def test_same_checkpoint_repeat(self):
        other = self.root / "other"
        generate(other)
        result = repeat_check(self.root, other, "opd-4")
        self.assertEqual(result["changed_success_starts"], [])
        path = "test-opd-4.jsonl"
        (other / path).write_bytes((self.root / path).read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate episode IDs"):
            repeat_check(self.root, other, "opd-4")

    def test_paced_waypoint_preserves_execution_window(self):
        sim = Simulation.__new__(Simulation)
        sim.env = type("Scene", (), {"check_success": lambda self: False})()
        sim.obs = {}
        sim.steps = 0
        sim.horizon = 6
        sim.pace_native = True

        class Controller:
            def __init__(self, *args):
                pass

            def move(self, budget):
                return {}, [0] * budget, [], True, "budget"

        sim.controller = Controller
        with (
            patch("simulation.time.perf_counter", side_effect=[10, 10.01]),
            patch("simulation.time.sleep") as sleep,
        ):
            result = sim.step({})
        self.assertAlmostEqual(sleep.call_args.args[0], 0.29)
        self.assertEqual((result.native_steps, result.stop_reason), (6, "native_limit"))

    def test_update_spans_share_command_clock(self):
        ticks = iter([100, 150, 200, 400])
        timer = UpdateTimer(lambda: next(ticks))
        with timer.measure():
            with self.assertRaisesRegex(ValueError, "synchronize"):
                timer.finish(50)
        with self.assertRaises(RuntimeError):
            with timer.measure():
                raise RuntimeError("failed update")
        spans = timer.finish(50)
        self.assertEqual(
            [(s["start_ns"], s["end_ns"], s["completed"]) for s in spans],
            [(50, 100, True), (150, 350, False)],
        )

    def test_policy_lifecycle_and_resume(self):
        out = self.root / "new"
        bind_protocol(out, self.p)
        c = self.p["conditions"][-1]
        policies = []

        def factory(*args):
            self.assertEqual(args[-1], 10.0)
            policies.append(MeasuredAdapter())
            return policies[-1]

        with (
            patch("experiment.Simulation", FakeSim),
            patch("experiment.make_policy", factory),
        ):
            run_scheduler(self.p, c, out, 10.0)
            run_scheduler(self.p, c, out, 10.0)
        self.assertEqual(len(policies), 5)
        self.assertEqual(policies[0].seen, self.p["stream_starts"])
        self.assertEqual([p.seen[0] for p in policies[1:]], self.p["test_starts"])
        rows = [
            json.loads(x)
            for x in (out / "scheduler-timing-uniform/test-timing-uniform.jsonl")
            .read_text()
            .splitlines()
        ]
        self.assertEqual(rows[-1]["profile"]["student_action_ms"], [1])

    def test_validation_and_test_retry_share_one_training_stream(self):
        out = self.root / "retry"
        bind_protocol(out, self.p)
        c = self.p["conditions"][-1]
        factories = []

        def load(config, *args):
            factories.append(config["role"])
            return MeasuredAdapter()

        with (
            patch("experiment.Simulation", FakeSim),
            patch("experiment.make_policy", load),
        ):
            run_scheduler(self.p, c, out, 10, validation_only=True)
        bundle = out / ("scheduler-" + c["id"])
        with (
            patch("experiment.Simulation", FakeSim),
            patch("experiment.make_policy", side_effect=ConnectionError("offline")),
        ):
            with self.assertRaises(ConnectionError):
                run_scheduler(self.p, c, out, 10)
        self.assertTrue((bundle / "snapshot-id.txt").exists())
        self.assertFalse((bundle / f"test-{c['id']}.jsonl").exists())
        with (
            patch("experiment.Simulation", FakeSim),
            patch("experiment.make_policy", load),
        ):
            run_scheduler(self.p, c, out, 10)
        self.assertEqual(factories.count("scheduler"), 1)
        (bundle / "student" / "weights.txt").write_text("modified")
        with self.assertRaisesRegex(ValueError, "snapshot has changed"):
            run_scheduler(self.p, c, out, 10)

    def test_trace_matching_and_training_contrast(self):
        trace = self.root / "sample.npz"
        np.savez(
            trace,
            header=json.dumps(
                dict(
                    protocol=digest(self.p),
                    instruction="test",
                    start=40,
                    seed=7,
                    frames=["a", "b", "c", "d"],
                )
            ),
            a=1,
            b=2,
            c=3,
            d=4,
        )
        policies = []

        def factory(*args):
            policies.append(MeasuredAdapter())
            return policies[-1]

        with patch("replay.make_policy", factory):
            result = replay(self.p, self.p["conditions"][-1], trace, 0.1, 1, 2)
        self.assertEqual([p.training for p in policies], [False, True, True, False])
        self.assertTrue(all(p.seen == [1, 2, 3, 4] for p in policies))
        self.assertTrue(
            all(
                row["training_contrast"] == "verified" and row["matched_actions"]
                for row in result["paired_differences"]
            )
        )
        self.assertEqual(len(result["runs"][0]["commands"]), 3)

    def test_external_rewards_are_not_relabeled_as_success(self):
        line = '{"step":12,"uid":"repeat","score":0.25,"data_source":"libero"}\n'
        rows = summarize_scores(io.StringIO(line + line))
        self.assertEqual(
            rows, [dict(step=12, data_source="libero", episodes=2, mean_score=0.25)]
        )


if __name__ == "__main__":
    unittest.main()
