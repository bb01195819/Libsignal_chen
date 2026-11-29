#!/usr/bin/env python3
"""Aggregate the frozen ML V1--V5 Xuancheng evaluation metrics."""

import csv
import json
from pathlib import Path
import statistics


ROOT = Path("data/output_data/tsc/ml_v1_v5_xuancheng_generalization_20261013")
OUT = Path("analysis/xuancheng_ml_v1_v5_generalization")
FLOWS = {
    "xuancheng_0403h00_v2": ("4/3 00:00 v2", 2694, "medium/reference"),
    "xuancheng_0406h03_v2": ("4/6 03:00 v2", 981, "low"),
    "xuancheng_0405h05_v2": ("4/5 05:00 v2", 2947, "medium"),
    "xuancheng_0407h10_v2": ("4/7 10:00 v2", 16890, "high"),
}
FIELDS = {
    "travel_time_s": "average_travel_time_completed_vehicles_seconds",
    "mean_waiting_vehicles": "mean_waiting_vehicles_per_decision",
    "max_waiting_vehicles": "max_waiting_vehicles_at_decision",
    "throughput": "completed_vehicles",
    "completion_rate": "completion_rate",
    "active_or_waiting_at_end": "active_or_waiting_vehicles_at_end",
}


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


def fmt(mean, sd, digits=2):
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def main():
    rows = []
    for network, (label, demand, demand_class) in FLOWS.items():
        for variant in ("v1", "v2", "v3", "v4", "v5"):
            runs = []
            for seed in (0, 1, 2):
                path = ROOT / f"{variant}_{network}_seed{seed}" / "metrics.json"
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not payload.get("complete"):
                    raise RuntimeError(f"incomplete evaluation: {path}")
                if payload["eligible_demand_vehicles"] != demand:
                    raise RuntimeError(
                        f"demand mismatch: {path}: {payload['eligible_demand_vehicles']} != {demand}"
                    )
                runs.append(payload)
            row = {
                "test_flow": label,
                "traffic_demand": demand,
                "demand_class": demand_class,
                "model": "ML " + variant.upper(),
                "n": len(runs),
            }
            for out_name, metric_name in FIELDS.items():
                mean, sd = mean_sd([float(run[metric_name]) for run in runs])
                row[out_name + "_mean"] = mean
                row[out_name + "_sd"] = sd
            rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Xuancheng ML V1–V5 generalization evaluation",
        "",
        "所有模型皆載入訓練完成的最佳 checkpoint，以 evaluation mode 在相同 v2 路網與 flow 上推論；模型不更新，且 replay 關閉。數值為 CityFlow simulator seeds 0、1、2 的平均 ± 樣本標準差。",
        "",
        "| 測試 Flow | Demand | 模型 | N | Travel time (s) ↓ | 平均等待車數 ↓ | 最大等待車數 ↓ | Throughput ↑ | 完成率 ↑ | 結束未完成車數 ↓ |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {test_flow} | {traffic_demand:,} ({demand_class}) | {model} | {n} | {travel} | {waiting} | {max_waiting} | {throughput} | {completion} | {active} |".format(
                **row,
                travel=fmt(row["travel_time_s_mean"], row["travel_time_s_sd"]),
                waiting=fmt(row["mean_waiting_vehicles_mean"], row["mean_waiting_vehicles_sd"]),
                max_waiting=fmt(row["max_waiting_vehicles_mean"], row["max_waiting_vehicles_sd"]),
                throughput=fmt(row["throughput_mean"], row["throughput_sd"], 1),
                completion=fmt(row["completion_rate_mean"] * 100, row["completion_rate_sd"] * 100) + "%",
                active=fmt(row["active_or_waiting_at_end_mean"], row["active_or_waiting_at_end_sd"], 1),
            )
        )
    lines.extend([
        "",
        "`Throughput` 是修正後的完成車輛數；完成率 = Throughput / 測試結束前應出發的 demand。Travel time 僅涵蓋已完成車輛。",
        "",
        "此處的等待指標是全路網每個決策點的等待車輛總數，不是 LibSignal agent logger 中依路口正規化的 `Queue`，兩者不可直接混為同一欄。",
        "",
        "V5 的 `best_training_return.pt` 選中 update 0；檢查確認其 actor 權重與來源 V4 checkpoint 的 EMA actor 逐張量完全相同，所以 V4、V5 在相同 seed 下得到完全相同結果。V5 這一列代表尚未超越 V4 初始化點，而不是一個獨立的新策略改善。",
        "",
        "就完成率而言，V4/V5 在 4/3 與 4/5 最佳，並在低需求 4/6 與 V2 接近；高需求 4/7 則由 V1 最佳（58.86%），顯示沒有單一版本在所有 demand 都占優。",
    ])
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT / "README.md")


if __name__ == "__main__":
    main()
