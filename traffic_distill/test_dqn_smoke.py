"""Simulator-independent safety/label checks for the optional DQN runner."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from .dqn_smoke import combine_records, greedy_actions, runtime_config, sha256, write_json


class RunnerTests(unittest.TestCase):
    def test_runtime_config_copy_does_not_modify_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("roadnet.json", "flow.json", "replacement.json"):
                write_json(root / name, {})
            config = {"dir": str(root), "roadnetFile": "roadnet.json", "flowFile": "flow.json",
                      "seed": 0, "saveReplay": True, "rlTrafficLight": False,
                      "roadnetLogFile": "existing.json", "replayLogFile": "existing.txt"}
            source = root / "source.cfg"
            write_json(source, config)
            before = sha256(source)
            copied = runtime_config({"sim_config": str(source), "flow_file": "replacement.json"}, 7)
            self.assertEqual(sha256(source), before)
            self.assertEqual(copied["seed"], 7)
            self.assertEqual(copied["flowFile"], "replacement.json")
            self.assertFalse(copied["saveReplay"])
            self.assertTrue(copied["rlTrafficLight"])
            self.assertNotEqual(copied["replayLogFile"], config["replayLogFile"])

    def test_missing_simulator_input_fails_before_world_creation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.cfg"
            write_json(path, {"dir": directory, "roadnetFile": "absent.json", "flowFile": "absent.json"})
            with self.assertRaises(FileNotFoundError):
                runtime_config({"sim_config": str(path)}, 0)

    def test_json_results_refuse_overwrite(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            write_json(path, {"first": True})
            with self.assertRaises(FileExistsError):
                write_json(path, {"first": False})
            self.assertEqual(json.loads(path.read_text()), {"first": True})

    def test_record_merge_keeps_identity_and_refuses_overwrite(self):
        from .collector import AtomicJSONLWriter
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "a.jsonl", root / "merged.jsonl"
            with AtomicJSONLWriter(source) as writer:
                writer.write({"network_id": "A", "episode_id": "train", "step": 0})
                writer.write({"network_id": "B", "episode_id": "train", "step": 0})
            self.assertEqual(combine_records([source], destination, {"A"}), 1)
            self.assertEqual(json.loads(destination.read_text())["network_id"], "A")
            with self.assertRaises(FileExistsError):
                combine_records([source], destination)

    def test_greedy_action_uses_test_mode_and_native_observation(self):
        seen = []
        def get_action(ob, phase, test):
            seen.append((ob, phase, test))
            return np.array([2], dtype=np.int64)
        agent = SimpleNamespace(id="junction", action_space=SimpleNamespace(n=4),
                                get_ob=lambda: "native_observation", get_phase=lambda: "native_phase",
                                get_action=get_action)
        self.assertEqual(greedy_actions([agent]), {"junction": 2})
        self.assertEqual(seen, [("native_observation", "native_phase", True)])

    def test_invalid_teacher_actions_are_rejected(self):
        for action in ([], [1, 2], [True], [1.5], [-1], [4]):
            with self.subTest(action=action):
                agent = SimpleNamespace(id="junction", action_space=SimpleNamespace(n=4),
                                        get_ob=lambda: None, get_phase=lambda: None,
                                        get_action=lambda *args, **kwargs: action)
                with self.assertRaises(ValueError):
                    greedy_actions([agent])


if __name__ == "__main__":
    unittest.main()
