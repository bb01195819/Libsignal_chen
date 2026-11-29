"""Retention boundaries and failure recovery without running long training."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import torch

from .checkpoints import PeriodicCheckpoints, atomic_torch_save, validate_schedule
from .train import build_parser, main


class CheckpointRetentionTests(unittest.TestCase):
    def test_every_ten_keeps_running_window_then_only_hundred_milestones(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            messages = []
            manager = PeriodicCheckpoints(output, 10, 100, emit=messages.append)
            for epoch in range(1, 301):
                event = manager.save(epoch, {"epoch": epoch, "weight": torch.tensor([epoch])})
                if epoch % 10:
                    self.assertIsNone(event)
                else:
                    expected = [value for value in range(10, epoch + 1, 10)
                                if value % 100 == 0 or value > epoch // 100 * 100]
                    actual = sorted(path.name for path in manager.directory.iterdir())
                    self.assertEqual(actual, ["epoch_{:04d}.pt".format(value) for value in expected])
                    self.assertEqual(event["saved"], "checkpoints/epoch_{:04d}.pt".format(epoch))
                    if epoch % 100 == 0:
                        self.assertEqual(len(event["deleted"]), 9)
            self.assertEqual(manager.snapshot()["retained_periodic"], [
                "checkpoints/epoch_0100.pt", "checkpoints/epoch_0200.pt", "checkpoints/epoch_0300.pt"])
            index = json.loads(manager.index_path.read_text())
            self.assertEqual(index, manager.snapshot())
            self.assertEqual(len(index["events"]), 30)
            self.assertTrue(any("checkpoint deleted:" in message for message in messages))

    def test_default_disables_periodic_files_and_preserves_existing_outputs(self):
        defaults = build_parser().parse_args(["--demo", "--output", "unused"])
        self.assertEqual(defaults.save_every, 0)
        self.assertEqual(defaults.keep_every, 100)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            best = output / "best.pt"
            best.write_bytes(b"existing best")
            manager = PeriodicCheckpoints(output)
            for epoch in (1, 10, 100, 300):
                self.assertIsNone(manager.save(epoch, {"epoch": epoch}))
            self.assertEqual(list(output.iterdir()), [best])
            self.assertEqual(best.read_bytes(), b"existing best")

    def test_unrelated_files_old_runs_and_best_are_never_pruned(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "new_run"
            output.mkdir()
            old = root / "old_run"
            old.mkdir()
            old_checkpoint = old / "epoch_0010.pt"
            old_checkpoint.write_bytes(b"old checkpoint")
            best = output / "best.pt"
            best.write_bytes(b"best survives")
            manager = PeriodicCheckpoints(output, 10, 100, emit=lambda message: None)
            unrelated = manager.directory / "epoch_0020.pt"
            unrelated.write_bytes(b"not created by manager")
            other = manager.directory / "notes.json"
            other.write_bytes(b"notes")
            manager.save(10, {"epoch": 10})
            manager.save(100, {"epoch": 100})
            self.assertEqual(old_checkpoint.read_bytes(), b"old checkpoint")
            self.assertEqual(best.read_bytes(), b"best survives")
            self.assertEqual(unrelated.read_bytes(), b"not created by manager")
            self.assertEqual(other.read_bytes(), b"notes")
            self.assertFalse((manager.directory / "epoch_0010.pt").exists())

    def test_replaced_symlink_and_modified_owned_file_are_preserved(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            manager = PeriodicCheckpoints(output, 10, 100, emit=lambda message: None)
            manager.save(10, {"epoch": 10})
            manager.save(20, {"epoch": 20})
            teacher = output / "teacher.pt"
            teacher.write_bytes(b"teacher must survive")
            linked = manager.directory / "epoch_0010.pt"
            linked.unlink()
            linked.symlink_to(teacher)
            modified = manager.directory / "epoch_0020.pt"
            modified.write_bytes(b"user replaced data")
            event = manager.save(100, {"epoch": 100})
            self.assertTrue(linked.is_symlink())
            self.assertEqual(teacher.read_bytes(), b"teacher must survive")
            self.assertEqual(modified.read_bytes(), b"user replaced data")
            self.assertFalse(event["deleted"])
            self.assertEqual(set(event["preserved_changed_paths"]), {
                "checkpoints/epoch_0010.pt", "checkpoints/epoch_0020.pt"})

    def test_preexisting_or_replaced_directory_is_not_treated_as_current_run(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            manager = PeriodicCheckpoints(output, 10, 100, emit=lambda message: None)
            with self.assertRaises(FileExistsError):
                PeriodicCheckpoints(output, 10, 100)
            manager.save(10, {"epoch": 10})
            archived = output / "archived"
            manager.directory.rename(archived)
            external = output / "external"
            external.mkdir()
            manager.directory.symlink_to(external, target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, "directory was replaced"):
                manager.save(100, {"epoch": 100})
            self.assertTrue((archived / "epoch_0010.pt").exists())
            self.assertEqual(list(external.iterdir()), [])

    def test_failed_or_colliding_milestone_save_cannot_prune_older_checkpoint(self):
        with TemporaryDirectory() as directory:
            manager = PeriodicCheckpoints(directory, 10, 100, emit=lambda message: None)
            manager.save(10, {"epoch": 10})
            with mock.patch("traffic_distill.checkpoints.torch.save", side_effect=RuntimeError("disk failure")):
                with self.assertRaisesRegex(RuntimeError, "disk failure"):
                    manager.save(100, {"epoch": 100})
            self.assertEqual([path.name for path in manager.directory.iterdir()], ["epoch_0010.pt"])
            collision = manager.directory / "epoch_0100.pt"
            collision.write_bytes(b"belongs to another writer")
            with self.assertRaises(FileExistsError):
                manager.save(100, {"epoch": 100})
            self.assertTrue((manager.directory / "epoch_0010.pt").exists())
            self.assertEqual(collision.read_bytes(), b"belongs to another writer")

    def test_complete_milestone_is_published_before_any_pruning(self):
        with TemporaryDirectory() as directory:
            manager = PeriodicCheckpoints(directory, 10, 100, emit=lambda message: None)
            manager.save(10, {"epoch": 10})
            real_unlink = Path.unlink
            observed = []

            def observe_unlink(path, *args, **kwargs):
                if path.name == "epoch_0010.pt":
                    payload = torch.load(manager.directory / "epoch_0100.pt", map_location="cpu")
                    self.assertEqual(payload["epoch"], 100)
                    observed.append(path.name)
                return real_unlink(path, *args, **kwargs)

            with mock.patch.object(Path, "unlink", new=observe_unlink):
                manager.save(100, {"epoch": 100})
            self.assertEqual(observed, ["epoch_0010.pt"])

    def test_failed_atomic_best_update_preserves_previous_complete_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            atomic_torch_save({"epoch": 1}, path)
            with mock.patch("traffic_distill.checkpoints.torch.save", side_effect=RuntimeError("write failed")):
                with self.assertRaisesRegex(RuntimeError, "write failed"):
                    atomic_torch_save({"epoch": 2}, path, replace=True)
            self.assertEqual(torch.load(path, map_location="cpu")["epoch"], 1)
            self.assertEqual([item.name for item in Path(directory).iterdir()], ["best.pt"])

    def test_invalid_schedules_are_rejected_before_any_output_is_created(self):
        for save_every, keep_every in ((-1, 100), (10, 0), (10, -100), (30, 100)):
            with self.subTest(save_every=save_every, keep_every=keep_every):
                with self.assertRaises(ValueError):
                    validate_schedule(save_every, keep_every)
                with TemporaryDirectory() as directory:
                    output = Path(directory) / "should_not_exist"
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        main(["--demo", "--output", str(output), "--save-every", str(save_every),
                              "--keep-every", str(keep_every)])
                    self.assertFalse(output.exists())

    def test_short_training_preserves_loadable_full_checkpoint_and_metrics(self):
        # Three actual epochs exercise integration; retention arithmetic above
        # covers 300 without launching the user's expensive training job.
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "training"
            summary = main(["--demo", "--output", str(output), "--epochs", "3",
                            "--d-model", "8", "--nhead", "2", "--spatial-layers", "1",
                            "--batch-size", "32", "--save-every", "1", "--keep-every", "2"])
            self.assertEqual(sorted(path.name for path in (output / "checkpoints").iterdir()),
                             ["epoch_0002.pt", "epoch_0003.pt"])
            self.assertTrue((output / "best.pt").is_file())
            checkpoint = torch.load(output / "checkpoints" / "epoch_0003.pt", map_location="cpu")
            self.assertEqual(checkpoint["epoch"], 3)
            self.assertTrue({"model_state_dict", "optimizer_state_dict", "model_config", "loss_config",
                             "feature_schema", "run_config", "validation"} <= set(checkpoint))
            from .model import ModelConfig, UniversalSignalStudent
            model = UniversalSignalStudent(ModelConfig(**checkpoint["model_config"]))
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            self.assertEqual(summary["checkpoint_retention"]["schedule"]["save_every"], 1)
            self.assertTrue(all(row["elapsed_seconds"] > 0 for row in summary["history"]))
            self.assertEqual(json.loads((output / "metrics.json").read_text()), summary)


if __name__ == "__main__":
    unittest.main()
