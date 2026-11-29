"""Non-simulator checks for the long-run entry point and progress metadata."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .cityflow_train import build_parser, main, save_status


class CityFlowRunTests(unittest.TestCase):
    def test_defaults_match_requested_schedule_and_larger_dataset(self):
        args = build_parser().parse_args(["--output", "unused"])
        self.assertEqual((args.epochs, args.save_every, args.keep_every), (300, 10, 100))
        self.assertEqual((args.train_decisions, args.val_decisions), (240, 84))
        self.assertGreaterEqual(args.val_warmup, args.train_warmup + args.train_decisions * args.action_interval)

    def test_status_can_be_atomically_replaced_without_temp_files(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "status.json"
            save_status(path, {"state": "collecting"})
            save_status(path, {"state": "training"})
            result = json.loads(path.read_text())
            self.assertEqual(result["state"], "training")
            self.assertGreater(result["process_id"], 0)
            self.assertIn("updated_utc", result)
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["status.json"])

    def test_invalid_schedule_and_overlapping_windows_fail_before_writes(self):
        for flags in (["--keep-every", "99"], ["--epochs", "0"], ["--val-warmup", "100"],
                      ["--train-warmup", "121"], ["--save-every", "0"]):
            with self.subTest(flags=flags), TemporaryDirectory() as directory:
                path = Path(directory) / "new-run"
                with self.assertRaises(SystemExit):
                    main(["--output", str(path)] + flags)
                self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
