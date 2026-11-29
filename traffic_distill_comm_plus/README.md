# Enhanced phase-communication distillation student

第三份獨立副本，訓練／推論不 import 或修改 `traffic_distill/`、`traffic_distill_comm/`。
只有舊版等價的回歸測試會讀取第二版模型作為對照。
新增可消融的壓力／回堵 logits 引導、零初始化通訊 residual、衰減 local 輔助蒸餾、warmup + cosine LR。
同一份 graph JSONL 可供第二、三版比較，checkpoint 則需各自訓練。

完整功能、方向定義、loss、snapshot schema、收集與部署：
[增強版設計文件](../docs/unicorn_transformer_distillation_enhanced.md)。

短程合成消融並未顯示全開最好。若先試較簡單的「原通訊 + 啟發式」，加上
`--legacy-communication --no-auxiliary-distillation --no-lr-schedule`；預設全開是實驗組合。

From the LibSignal root with NumPy and PyTorch >= 1.13:

```bash
python -m unittest discover -s traffic_distill_comm_plus -t . -v
python -m traffic_distill_comm_plus.train --demo --output /tmp/distill-plus-demo
python -m traffic_distill_comm_plus.benchmark --epochs 8 --seeds 0 1 2 --output /tmp/distill-plus-comparison
```

One JSONL line is an intact network snapshot. Never form neighbors from
unrelated timesteps, episodes, flows or networks. Attention uses student
candidate intents and current observations, not teacher answers/future actions.

`CommunicationPolicy.act(step, return_attention=True)` reports per-phase incoming
and outgoing neighbor attention. Attention is learned relevance, not causal
impact. The demo is synthetic and is not evidence of improved traffic control.
Trace 也輸出通訊 gate 與 heuristic 調整量；gate 為零時 attention 尚未影響最後決策。

真實 RL 示範資料：

```bash
python -m traffic_distill_comm_plus.train \
  --train train_graphs.jsonl --val val_graphs.jsonl --split-by network \
  --epochs 30 --output data/output_data/distill_plus_run1
```

重現第二版計算的 control 設定：

```bash
python -m traffic_distill_comm_plus.train --demo \
  --no-heuristic --legacy-communication --no-auxiliary-distillation --no-lr-schedule \
  --output /tmp/distill-plus-control
```

所有輸出路徑必須不存在或為空，不覆寫舊訓練成果。
