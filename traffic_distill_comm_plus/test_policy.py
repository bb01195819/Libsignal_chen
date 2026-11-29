"""Checkpoint and human-readable phase-message trace integration checks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import FEATURE_SCHEMA
from .model import CommunicationConfig, CommunicationStudent
from .policy import CommunicationPolicy
from .train import _synthetic_records


class SnapshotAdapter:
    def __init__(self):
        self.snapshot = _synthetic_records(9, ["fixture"])[0]
        self.was_reset = False

    def observe_network(self, step, phase_masks=None):
        return self.snapshot

    def reset(self):
        self.was_reset = True


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.adapter = SnapshotAdapter()
        self.model = CommunicationStudent(CommunicationConfig(d_model=16, nhead=2, dropout=0.))

    def test_inference_and_trace_use_real_phase_ids_and_normalized_weights(self):
        policy = CommunicationPolicy(self.model, self.adapter)
        result = policy.act(0, return_attention=True, top_k=100)
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result["actions"]), len(self.adapter.snapshot["nodes"]))
        self.assertEqual(result["communication"]["communication_scales"], [0.])
        self.assertAlmostEqual(result["communication"]["heuristic_scale"], .1, places=6)
        for row in result["communication"]["phases"]:
            self.assertIn(row["phase_id"], (11, 14, 17))
            for direction in ("incoming", "outgoing"):
                total = sum(edge["attention"] for edge in row[direction]) + row[direction + "_null_attention"]
                self.assertAlmostEqual(total, 1., places=6)
        self.model.train()
        self.assertEqual(policy.act(0), result["actions"])
        policy.reset()
        self.assertTrue(self.adapter.was_reset)

    def test_checkpoint_reload_preserves_actions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"feature_schema": FEATURE_SCHEMA, "model_config": self.model.config_dict(),
                        "model_state_dict": self.model.state_dict()}, path)
            loaded = CommunicationPolicy.from_checkpoint(path, self.adapter)
            self.assertEqual(loaded.act(0), CommunicationPolicy(self.model, self.adapter).act(0))

    def test_local_only_checkpoint_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.pt"
            torch.save({"feature_schema": "unicorn_cityflow_proxy_v1"}, path)
            with self.assertRaisesRegex(ValueError, "phase-communication"):
                CommunicationPolicy.from_checkpoint(path, self.adapter)

    def test_baseline_checkpoint_requires_explicit_architecture_conversion(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.pt"
            torch.save({"feature_schema": FEATURE_SCHEMA, "model_state_dict": {}}, path)
            with self.assertRaisesRegex(ValueError, "enhanced phase-communication"):
                CommunicationPolicy.from_checkpoint(path, self.adapter)


if __name__ == "__main__":
    unittest.main()
