# 最初版 student：三個 network 的真實 DQN 老師執行測試

結論：**最初版 `traffic_distill` 可以完成真實資料蒐集、混合路網訓練、checkpoint 重載與 CityFlow 控制。**
本次沒有修改 model、loss 或原訓練器，只新增 opt-in 的 `dqn_smoke.py` 和 teacher manifest。
這是短程功能驗證，不代表已學得好、收斂、降低旅行時間或成功泛化到未見路網。

## 本次實際執行

2026-10-05，在既有 `tsc` 容器，以 CPU、PyTorch 2.4、Torch／CityFlow 各 1 thread 執行。
完整 collection → 3 epochs → 三路網 deployment smoke 的程式內耗時約 57.5 秒。

| 路網 | DQN 路口模型數 | 訓練樣本 | 驗證樣本 | 最佳 checkpoint 動作一致率 |
|---|---:|---:|---:|---:|
| 杭州 hz4x4 | 16 | 384 | 192 | 2.60% |
| 科隆 cologne1 | 1 | 24 | 12 | 58.33% |
| 宣城 xuancheng | 119 | 2,856 | 1,428 | 21.43% |
| 合計／場景等權平均 | 136 | 3,264 | 1,632 | 27.46% |

每個路網固定讀取 epoch **200** 的 DQN checkpoint set，不根據本次 validation 選老師。
宣城使用 `xuancheng_dqn_timeslices_od_repaired_200` 及其已訓練的
`flow_2023_04_02_hour15_cityflow_od_repaired.json`，不是 runtime config 殘留的 held-out 04/07 flow。
杭州與科隆沿用各自 CityFlow config 的 roadnet／flow。
精確模型路徑見 [teacher manifest](../traffic_distill/dqn_smoke_manifest.json)。

標籤是每個 DQN 在當前世界狀態的 greedy action，`test=True`、不使用 epsilon 探索。
同一個 action 也是接著送給 World 的控制指令；黃燈轉換可能延後實際綠燈啟用，
所以標籤代表「這次要求的候選 phase」，不是模擬器轉換過程中的瞬時 phase。
這一輪未使用 Q 軟標籤、多老師選擇或 Q 尺度校準。
teacher `quality=0` 是單一老師下不影響結果的 schema placeholder，不是假造的品質評分。

## 切分與指標

- 訓練：每路網独立 episode，simulator seed 0；DQN 控制暖機 120 steps 後，取 24 個 decision snapshots，時間 120～350 秒。
- 驗證：另一個 episode，simulator seed 1；暖機 600 steps 後，取 12 個 snapshots，時間 600～710 秒。
- 每 10 simulation steps 決策一次；本次三個 config 的 interval 都是 1 秒。
- 每個 snapshot 收集所有路口；每路口最多 4 個歷史 frame，第一筆不足 4 frame 時用既有 history mask。
- 所有路網的收集 snapshots 都已有車輛，並非空場景標籤測試。
- 用原訓練器 `--split-by episode`、batch size 32、3 epochs；scenario-balanced sampling 保留。

同一 network／flow 會出現在 train 與 val；只是 episode、seed、取樣時間窗分開。
這不是跨 network 的 held-out 測試，也不是完全獨立的需求樣本。
沒有將同一條 rollout 的相鄰時間點隨機拆到兩邊。

| 階段 | 場景平均驗證 loss（NLL）↓ | 場景平均動作一致率 |
|---|---:|---:|
| 初始模型 | 1.7591 | 22.95% |
| Epoch 1 | 1.7536 | 24.61% |
| Epoch 2，選為 best | 1.6316 | 27.46% |
| Epoch 3 | 1.6902 | 24.47% |

輸出檔欄位仍沿用 `macro_teacher_kl`；因本次全是 one-hot action labels、T=1，
該值等於 action negative log likelihood／交叉熵，不是一般 Q 分布蒸餾的 KL 設定。
平均值改善主要來自科隆；不能掩蓋杭州與宣城目前模仿仍弱。
科隆驗證只有 12 筆，一致率變動不宜解讀為可靠的泛化提升。
目前資料量、訓練長度与評估範圍只適合確認流程，尚無法判定造成低一致率的原因。

## 推論與保護檢查

`student/best.pt` 已重新載入，同一 student 在杭州／科隆／宣城各控制 3 次決策、30 simulation steps。
三路網都成功，所有動作都在各路口候選範圍內，這段執行沒有載入 DQN 老師。
尚未做完整一小時的 teacher／student travel-time 比較。

載入時嚴格檢查 136 個 checkpoint 的 shape 和 finite weights，保留原生 DQN lane ordering。
科隆 simulator phases 是 `[0,2,4,6]`，沒有誤當成 `[1,2,3,4]`。
每個 checkpoint 的 hash、rank、路口 ID、phase IDs、lane order、roadnet／flow hash 都存入收集摘要。

既有 sim config 沒有改寫，新 runtime configs 只放在本次輸出目錄且 replay 關閉；
原 config 前後 hashes 一致。沒有更新 teacher weights，也沒有啟動或停止既有 RL trainer。
新增 runner 的 6 項測試及既有 28 項測試，在 PyTorch 1.13／2.4 都通過。

舊 checkpoint 是 bare state_dict，且 DQN 的 save_model 保存 target network。
歷史模型 seed、當時的路網 hash／lane mapping 未完整留存，因此這次只能核對現行對應 roadnet 的形狀与順序，
不能聲稱已恢復所有歷史訓練條件。

## 檔案與重跑

輸出目錄：[distill_dqn_original_smoke_20261005_run1](../data/output_data/tsc/distill_dqn_original_smoke_20261005_run1/)。

- [完整摘要](../data/output_data/tsc/distill_dqn_original_smoke_20261005_run1/summary.json)
- [訓練曲線與各路網指標](../data/output_data/tsc/distill_dqn_original_smoke_20261005_run1/student/metrics.json)
- [student checkpoint](../data/output_data/tsc/distill_dqn_original_smoke_20261005_run1/student/best.pt)
- `train.jsonl`／`val.jsonl` 以及三路網個別 JSONL 已保存，後續不必每次重收。

完整重跑必須換一個新／空 output：

```bash
docker exec -w /DaRL/LibSignal tsc python -m traffic_distill.dqn_smoke \
  --output data/output_data/tsc/distill_dqn_original_smoke_new_run
```

只使用已收集資料重新訓練原模型，可獨立執行：

```bash
docker exec -w /DaRL/LibSignal tsc python -m traffic_distill.train \
  --train data/output_data/tsc/distill_dqn_original_smoke_20261005_run1/train.jsonl \
  --val data/output_data/tsc/distill_dqn_original_smoke_20261005_run1/val.jsonl \
  --split-by episode --epochs 20 --batch-size 32 --threads 1 --device cpu \
  --output data/output_data/tsc/distill_dqn_original_longer_new_run
```

上面較長訓練命令只是重跑方式，本次沒有額外執行 20 epochs。
