"""Paired SYNTHETIC comparison, not a traffic-control benchmark.

Both variants receive identical data, seeds, sampling, epochs and CPU threads.
Baseline flags reproduce communication-v2 computation in this copied package.
No untouched test set: these results are development diagnostics only.
"""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import time

from .train import main as train


VARIANTS = {
    "communication_v2_equivalent": ["--no-heuristic", "--legacy-communication",
                                    "--no-auxiliary-distillation", "--no-lr-schedule"],
    "enhanced": [],
}
ABLATIONS = {
    "no_heuristic": ["--no-heuristic"],
    "no_residual_gate": ["--legacy-communication"],
    "no_auxiliary": ["--no-auxiliary-distillation"],
    "no_schedule": ["--no-lr-schedule"],
    "heuristic_only": ["--legacy-communication", "--no-auxiliary-distillation", "--no-lr-schedule"],
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="new or empty directory")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--ablations", action="store_true", help="also test individual additions switched off")
    args = parser.parse_args(argv)
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("positive epochs and distinct seeds required")
    output = Path(args.output).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("refusing to overwrite nonempty output: {}".format(output))
    output.mkdir(parents=True, exist_ok=True)
    selected_variants = dict(VARIANTS)
    if args.ablations:
        selected_variants.update(ABLATIONS)
    rows = []
    for index, seed in enumerate(args.seeds):
        variants = list(selected_variants.items())
        if index % 2:
            variants.reverse()
        hashes = []
        for name, flags in variants:
            destination = output / "{}_seed{}".format(name, seed)
            arguments = ["--demo", "--output", str(destination), "--epochs", str(args.epochs),
                         "--seed", str(seed), "--device", "cpu", "--threads", "1"] + flags
            start = time.perf_counter()
            with (output / "{}_seed{}.log".format(name, seed)).open("x", encoding="utf-8") as log:
                with contextlib.redirect_stdout(log):
                    result = train(arguments)
            elapsed = time.perf_counter() - start
            data_hashes = {part: hashlib.sha256((destination / ("synthetic_" + part + ".jsonl")).read_bytes()).hexdigest()
                           for part in ("train", "val")}
            hashes.append(data_hashes)
            best = result["history"][result["best_epoch"] - 1]
            row = {"variant": name, "seed": seed, "epochs": args.epochs,
                   "best_epoch": result["best_epoch"],
                   "initial_teacher_kl": result["initial_validation"]["macro_teacher_kl"],
                   "best_teacher_kl": result["best_macro_teacher_kl"],
                   "last_teacher_kl": result["history"][-1]["validation"]["macro_teacher_kl"],
                   "best_epoch_agreement": best["validation"]["macro_teacher_agreement"],
                   "elapsed_seconds_including_io": elapsed, "data_sha256": data_hashes}
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
        if any(value != hashes[0] for value in hashes[1:]):
            raise RuntimeError("paired variants did not receive identical data")
    aggregates = {}
    for variant in selected_variants:
        selected = [row for row in rows if row["variant"] == variant]
        aggregates[variant] = {
            key: {"mean": statistics.mean([row[key] for row in selected]),
                  "population_std": statistics.pstdev([row[key] for row in selected])}
            for key in ("best_teacher_kl", "last_teacher_kl", "best_epoch_agreement", "elapsed_seconds_including_io")
        }
    report = {"synthetic": True, "epochs": args.epochs, "seeds": args.seeds,
              "variant_flags": selected_variants, "rows": rows, "aggregates": aggregates,
              "limitations": ["Rule labels overlap the pressure prior; not unbiased evidence for real RL teachers.",
                              "Validation metrics are development diagnostics, not an untouched test result.",
                              "Equal optimizer steps do not imply equal wall-clock compute.",
                              "No travel time, throughput, safety, or real network generalization was evaluated."]}
    with (output / "comparison.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(aggregates, indent=2, allow_nan=False), flush=True)
    return report


if __name__ == "__main__":
    main()
