"""Collect resumable V2 graph data and derive aligned V1 local records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from traffic_distill.data import validate_record
from traffic_distill.dqn_smoke import write_json
from traffic_distill_comm.cityflow_train import collect_episode, combine_graphs
from traffic_distill_comm.data import validate_graph_record


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_cached(summary_path: Path, expected_decisions: int) -> dict | None:
    if not summary_path.is_file():
        return None
    try:
        row = json.loads(summary_path.read_text(encoding="utf-8"))
        path = Path(row["path"])
        if (row["graph_snapshots"] == expected_decisions and path.is_file()
                and sha256(path) == row["data_sha256"]):
            return row
    except (KeyError, ValueError, OSError, json.JSONDecodeError):
        pass
    return None


def graph_to_local(source: Path, destination: Path) -> int:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    count = 0
    with source.open(encoding="utf-8") as rows, temporary.open("w", encoding="utf-8") as output:
        for line_number, line in enumerate(rows, 1):
            graph = json.loads(line)
            validate_graph_record(graph, require_targets=True)
            for raw_node in graph["nodes"]:
                node = dict(raw_node)
                for key in ("network_id", "flow_id", "episode_id", "step"):
                    node[key] = graph[key]
                validate_record(node, require_targets=True)
                output.write(json.dumps(node, ensure_ascii=False, separators=(",", ":")))
                output.write("\n")
                count += 1
    temporary.replace(destination)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-decisions", type=int, default=240)
    parser.add_argument("--val-decisions", type=int, default=84)
    parser.add_argument("--train-warmup", type=int, default=120)
    parser.add_argument("--val-warmup", type=int, default=2700)
    parser.add_argument("--action-interval", type=int, default=10)
    args = parser.parse_args()

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    specs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["networks"]
    collection = []
    protocol = (
        ("train", 0, args.train_warmup, args.train_decisions),
        ("val", 1, args.val_warmup, args.val_decisions),
    )
    for spec in specs:
        for split, seed, warmup, decisions in protocol:
            summary_path = output / f"{spec['network_id']}_{split}_collection.json"
            cached = valid_cached(summary_path, decisions)
            if cached is not None:
                print(f"REUSE network={spec['network_id']} split={split}", flush=True)
                collection.append(cached)
                continue
            print(f"COLLECT network={spec['network_id']} split={split}", flush=True)
            row = collect_episode(
                spec, output, split, seed=seed, warmup=warmup,
                decisions=decisions, action_interval=args.action_interval,
            )
            write_json(summary_path, row)
            collection.append(row)

    graph_counts = {}
    local_counts = {}
    for split in ("train", "val"):
        paths = [row["path"] for row in collection if row["split"] == split]
        graph_destination = output / f"{split}_graphs.jsonl"
        graph_counts[split] = combine_graphs(paths, graph_destination)
        local_counts[split] = graph_to_local(
            graph_destination, output / f"{split}_local.jsonl"
        )
    summary = {
        "complete": True,
        "manifest": str(Path(args.manifest).resolve()),
        "networks": [spec["network_id"] for spec in specs],
        "graph_snapshots": graph_counts,
        "local_records": local_counts,
        "collections": collection,
    }
    write_json(output / "collection_summary.json", summary)
    print(json.dumps(summary | {"collections": len(collection)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
