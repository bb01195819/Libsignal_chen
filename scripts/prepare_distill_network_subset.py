"""Build aligned local and graph distillation datasets for a network subset.

The communication collector stores one synchronized graph per JSONL row.  Each
node in that graph is also a valid V1 local observation after the graph metadata
is merged into it.  This utility therefore prepares V1 and V2--V4 data from the
same teacher-controlled states instead of recollecting different trajectories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Dict, Iterable, Mapping, TextIO

from traffic_distill.data import validate_record
from traffic_distill_comm.data import validate_graph_record


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping) -> None:
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + "-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _open_atomic_text(path: Path):
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + "-", dir=str(path.parent))
    return os.fdopen(fd, "w", encoding="utf-8"), Path(temporary)


def _write_line(stream: TextIO, value: Mapping) -> None:
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    stream.write("\n")


def _merged_node(graph: Mapping, node: Mapping) -> Dict:
    result = dict(node)
    for key in ("network_id", "flow_id", "episode_id", "step"):
        if key in result and result[key] != graph[key]:
            raise ValueError("node {} disagrees with graph metadata".format(key))
        result[key] = graph[key]
    return result


def _convert_split(
    source_run: Path,
    network_ids: Iterable[str],
    split: str,
    graph_destination: Path,
    local_destination: Path,
) -> Dict[str, object]:
    graph_stream, graph_temporary = _open_atomic_text(graph_destination)
    local_stream, local_temporary = _open_atomic_text(local_destination)
    graph_count = 0
    local_count = 0
    by_network: Dict[str, Dict[str, int]] = {}
    try:
        with graph_stream, local_stream:
            for network_id in network_ids:
                source = source_run / "{}_{}_graphs.jsonl".format(network_id, split)
                if not source.is_file():
                    raise FileNotFoundError("missing source graph JSONL: " + str(source))
                network_graphs = 0
                network_nodes = 0
                with source.open(encoding="utf-8") as rows:
                    for line_number, line in enumerate(rows, 1):
                        if not line.strip():
                            continue
                        try:
                            graph = json.loads(line)
                            validate_graph_record(graph, require_targets=True)
                        except (ValueError, TypeError, KeyError) as error:
                            raise ValueError("{}:{}: {}".format(source, line_number, error)) from error
                        if graph["network_id"] != network_id:
                            raise ValueError(
                                "{}:{} contains network {!r}, expected {!r}".format(
                                    source, line_number, graph["network_id"], network_id
                                )
                            )
                        _write_line(graph_stream, graph)
                        graph_count += 1
                        network_graphs += 1
                        for raw_node in graph["nodes"]:
                            node = _merged_node(graph, raw_node)
                            validate_record(node, require_targets=True)
                            _write_line(local_stream, node)
                            local_count += 1
                            network_nodes += 1
                if network_graphs == 0:
                    raise ValueError("source dataset is empty: " + str(source))
                by_network[network_id] = {
                    "graph_snapshots": network_graphs,
                    "local_decisions": network_nodes,
                }
            graph_stream.flush()
            os.fsync(graph_stream.fileno())
            local_stream.flush()
            os.fsync(local_stream.fileno())
        os.replace(graph_temporary, graph_destination)
        os.replace(local_temporary, local_destination)
    finally:
        for temporary in (graph_temporary, local_temporary):
            if temporary.exists():
                temporary.unlink()
    return {
        "graph_snapshots": graph_count,
        "local_decisions": local_count,
        "by_network": by_network,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--exclude", nargs="+", required=True)
    return parser


def main(argv=None) -> Dict[str, object]:
    args = build_parser().parse_args(argv)
    manifest_path = Path(args.source_manifest).resolve()
    source_run = Path(args.source_run).resolve()
    output = Path(args.output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("refusing to overwrite nonempty output: " + str(output))
    if not manifest_path.is_file() or not source_run.is_dir():
        raise FileNotFoundError("source manifest and source run must exist")
    output.mkdir(parents=True, exist_ok=True)

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    specs = payload.get("networks")
    if not isinstance(specs, list) or not specs:
        raise ValueError("source manifest needs a nonempty networks list")
    excluded = set(args.exclude)
    known = {spec["network_id"] for spec in specs}
    if excluded - known:
        raise ValueError("unknown excluded networks: " + repr(sorted(excluded - known)))
    selected = [spec for spec in specs if spec["network_id"] not in excluded]
    if not selected:
        raise ValueError("network selection is empty")
    network_ids = [spec["network_id"] for spec in selected]

    for spec in selected:
        model_directory = Path(spec["model_directory"])
        expected = int(spec["expected_intersections"])
        episode = int(spec["checkpoint_episode"])
        present = sum((model_directory / "{}_{}.pt".format(episode, rank)).is_file()
                      for rank in range(expected))
        if present != expected:
            raise FileNotFoundError(
                "teacher checkpoint count mismatch for {}: {}/{}".format(
                    spec["network_id"], present, expected
                )
            )

    filtered_manifest = {
        "description": (
            "Eleven-network lane-max-reward teacher subset. Manhattan 7x28 and "
            "Jinan 3x4 are deliberately excluded from V1--V5 training."
        ),
        "source_manifest": str(manifest_path),
        "excluded_networks": sorted(excluded),
        "networks": selected,
    }
    filtered_manifest_path = output / "manifest.json"
    _atomic_json(filtered_manifest_path, filtered_manifest)

    split_results = {}
    for split in ("train", "val"):
        split_results[split] = _convert_split(
            source_run,
            network_ids,
            split,
            output / (split + "_graphs.jsonl"),
            output / (split + "_local.jsonl"),
        )

    summary = {
        "complete": True,
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": _sha256(manifest_path),
        "source_run": str(source_run),
        "excluded_networks": sorted(excluded),
        "included_networks": network_ids,
        "splits": split_results,
        "artifacts": {
            name: {"path": str(output / name), "sha256": _sha256(output / name)}
            for name in (
                "manifest.json", "train_graphs.jsonl", "val_graphs.jsonl",
                "train_local.jsonl", "val_local.jsonl",
            )
        },
    }
    _atomic_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()
