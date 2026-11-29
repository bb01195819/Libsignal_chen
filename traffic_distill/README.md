# Traffic policy distillation prototype

Unicorn-inspired movement/phase inputs, a variable-size temporal/spatial
Transformer student, and validation-selected multi-teacher policy distillation.

完整架構、loss 推導、欄位定義、CityFlow 收集與部署範例：
[設計與使用文件](../docs/unicorn_transformer_distillation.md)。

From the LibSignal root, using an environment with NumPy and PyTorch >= 1.13:

```bash
python -m unittest traffic_distill.test_core traffic_distill.test_integration -v
python -m traffic_distill.train --demo --output /tmp/distill-demo
```

The demo uses explicitly synthetic rule labels. It is not an RL benchmark or
evidence of cross-network traffic performance. Existing RL runs are untouched.

真實 DQN 老師的小規模驗證（原 student 架構／loss 不變）：

```bash
docker exec -w /DaRL/LibSignal tsc python -m traffic_distill.dqn_smoke \
  --output data/output_data/tsc/distill_dqn_original_smoke_new_run
```

預設讀取 `dqn_smoke_manifest.json` 中杭州、科隆、宣城的固定 epoch-200 DQN，
以確定性動作標籤收集資料，訓練 3 epochs，再於三個路網重載 student 執行。
新 output 必須為空；既有 sim config／teacher checkpoint 不會修改。
本次是 pooled multi-network 的功能測試，不是未見 network 泛化或交通績效評估。
[2026-10-05 真實執行結果](../docs/unicorn_distillation_dqn_smoke_20261005.md)。

較完整的 CityFlow 蒐集與長時間訓練：

```bash
python -m traffic_distill.cityflow_train \
  --epochs 300 --save-every 10 --keep-every 100 \
  --output data/output_data/tsc/distill_dqn_original_cityflow_300ep_new_run
```

這會重新蒐集三個 network 的資料，不會重用小型 smoke JSONL。每 10 epochs
先保存完整 model／optimizer checkpoint；到 100、200、300 時，只清理該次
run 自己建立、未遭更動且不是 100 倍數的週期檔。`best.pt`、100 倍數模型、
既有老師／舊實驗與不相關檔案不會被清除。`status.json`、`metrics.json` 與
`checkpoint_index.json` 可用來監看階段、每 epoch 指標與實際保留／清理紀錄。
