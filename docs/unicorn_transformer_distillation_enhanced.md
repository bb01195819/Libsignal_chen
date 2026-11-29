# 第三版：壓力引導與可消融的通訊蒸餾增強版

新增獨立套件 `traffic_distill_comm_plus/`，前兩版完全保留。
本版已實作且可訓練，不只是一份架構提案；但沒有宣稱已改善真實交通。
訓練／推論程式不依賴前兩版，只有等價性回歸測試讀取第二版模型。

先說結論：**值得先測試壓力／回堵引導，但不要預設所有機制一起開就更好。**
三個 seed 的合成對照顯示，8 epochs 時單加啟發式的平均 best teacher KL 為 0.02867，
舊溝通版為 0.03359；全部開啟反而為 0.08466。
30 epochs 的完整組合也未在 best teacher KL 勝過舊版，詳見第 6 節。
這些是規則標籤的開發實驗，不能推論真實 RL 模仿或跨 network 的交通效益。

## 1. 延續的核心，以及這次新增的用途

原始構想保留：不同 network × flow 各自訓練 RL 老師，以共同的 validation 交通指標選老師，
在同一個交通狀態查詢答案，再訓練共享的 Transformer student。
第二版的雙向 phase attention 仍存在；不是把所有路口混成互不相關的分類樣本。

| 機制 | 實際功能 | 想解決的問題 | 注意事項 |
|---|---|---|---|
| 壓力／回堵 residual prior | 用現有 queue、下游 occupancy 提供小幅 phase 分數偏好 | 減少從零學習簡單交通規律的負擔 | 可學習、可關閉，不是強制選 max-pressure |
| 零初始化通訊 residual | 保留本地 phase 表徵，從零學習使用多少鄰居訊息 | 避免新通訊層一開始大幅改變本地決策 | 冷啟動可能較慢；短測試已觀察到這個風險 |
| 衰減的 local 輔助蒸餾 | 溝通前、溝通後都接受老師監督 | 讓本地 encoder 有直接的學習訊號 | 後期降到零，避免限制只有鄰居資訊才能解決的決策 |
| Warmup + cosine LR | 先提高再降低 learning rate | 提供可調的初期／後期更新幅度 | 小資料短預算下可能太早衰減，不保證加速 |
| 診斷與消融 | 紀錄每個 loss、gate、LR、耗時與相同 teacher KL | 找出真正有效的機制 | attention 不是因果影響，loss 也不是旅行時間 |

```text
同一時刻整個路網的歷史觀測
    ├─ 共享 movement / temporal / phase Transformer ── 本地 phase 表徵
    └─ queue + 下游 occupancy ── 有界壓力偏好 ──────────┐
                                                       │
本地表徵 ── 本地 logits + 壓力偏好 ── 輔助蒸餾 loss     │
    │                                                  │
    └─ incoming / outgoing phase attention             │
         └─ 零初始化 residual gate ── 最終 logits + 偏好 ┘
                                      └─ 主要蒸餾 loss
```

所有路口共用一套參數，交換各自不同的 phase 表徵。
預設模型有 321,091 個參數，比第二版只增加 2 個 scalar；輔助監督共用既有 head。
輸入仍是 [第二版 graph schema](unicorn_transformer_distillation_communication.md)，
`feature_schema = unicorn_cityflow_phase_comm_v1`，不需要重新增加感測欄位。
老師的答案不作為 actor 輸入；不同 phase 數、movement 數與路網大小用 mask 和圖結構處理。
這保留跨 flow／network 的設計前提，但不是已驗證的泛化保證。

## 2. 啟發式：給模型一個能修正的交通偏好

只讀最後一個有效歷史 frame。對 movement m：

```text
r[m] = clip(q_in[m] - q_out[m] - beta * q_in[m] * occupancy_out[m], -2, 2)
raw[p] = mean(r[m] for movements served by phase p)
centered[p] = raw[p] - mean(raw over legal phases)
H[p] = centered[p] / max(1, max(abs(centered) over legal phases))
logit[p] = neural_logit[p] + 2 * tanh(w_heuristic) * H[p]
```

`beta` 預設 0.5；有效 heuristic scale 初始為 0.1、絕對值上限 2。
模型可把偏好放大、縮小，甚至學成相反方向。H 有界，神經網路 logits 沒有被限制在此幅度內。
較多上游排隊提供服務需求；較多下游排隊／occupancy 降低再送車的偏好。
占用率沒有被硬解讀為道路完全堵塞，也沒有強制修改老師標籤。

非法 phase 不參與中心化，最後 logits 仍會 mask；只有一個合法 phase 時 H 全為零。
空 movement 的 all-red phase 原始值為零，中心化後仍可能相對其他 phase 有偏好。
先清除 padded 值再相乘，避免 `NaN * 0` 汙染結果。

這是 **PressLight / backpressure-inspired 的新啟發式**，不是原文公式重現：
PressLight 的 movement pressure 使用總車輛密度差，max-pressure 以 served movement pressure 的總和選動作；
本版使用 queue proxy、平均池化、額外 occupancy penalty，不能繼承原文理論保證。
來源：[PressLight，KDD 2019](https://faculty.ist.psu.edu/jessieli/Publications/2019-KDD-presslight.pdf)。

目前 CityFlow queue 是整條 lane 的數量除以 storage，occupancy 是 count × 車長 / lane 長度的 proxy；
共享轉向 lane 會在多個 movement 重複出現，不是真實 turn-level demand。
因此這是可消融的偏好，不是防回堵安全控制器。最小綠、黃燈、clearance 仍由合法 mask 與 World 負責。

## 3. 溝通：從保留本地表徵開始學習

保留第二版每個候選 phase 的 incoming／outgoing attention、edge features、null message、雙向門控。
差別在融合：

```text
第二版：h_next = LayerNorm(h + dropout(delta))
第三版：h_next = h + tanh(a_round) * dropout(delta)，a_round 初始為 0
delta = gate_in * incoming_message + gate_out * outgoing_message
```

零初始化時，最終 logits 精確等於本地 logits（兩者都含相同的 heuristic）。
第一步先學 a_round；attention 分支參數第一步 task gradient 為零是刻意的設計，
gate 更新後才開始學習訊息權重。這不是預先訓練好的 local 模型，也不保證一開始已有好策略。
每輪 gate 是所有路口／phase 共享的 scalar，不是每個路口另加 ID 參數。

來源是 [ReZero](https://proceedings.mlr.press/v161/bachlechner21a.html) 的零初始化 residual 思路，
本版使用 bounded tanh gate，是改寫而非完整重現；沒有套用其語言模型實驗的加速比例。
不對 delta 另外做 LayerNorm，避免把 null attention 已壓小的訊息重新放大。
`--legacy-communication` 可恢復第二版的融合公式。

`return_attention=True` 另外輸出：

- `communication_scales`：各輪有效 gate；可能為負。
- `heuristic_scale`：目前有效的啟發式係數。
- 每個 phase 的 `heuristic_logit_adjustment`。

**gate 為零時，即使 attention 權重非零，也沒有改變最後決策。**
因此不能單看注意力熱圖便宣稱模型已學到互相影響。
一輪仍只有一 hop，多輪才沿已建立的鄰接圖傳遞；未新增旅行時間對齊、通訊延遲／丟包或因果估計。

## 4. 損失與訓練方式

老師挑選、固定 Q scale 校準、best / mixture、合法 phase mask 都沿用第二版。
對有 Q／policy 分布的樣本，核心是溫度校準後的 KL，以及只對明確最佳動作啟用的 CE：

```text
D(logits) = T² * KL(teacher_T || student_T) + 0.2 * confidence_gated_CE
L = D(final_logits) + lambda(step) * D(local_logits)
lambda(step): 0.3 線性下降到 0
```

只有 action 標籤的樣本使用 T=1 的普通交叉熵，不額外疊 KL 或重複硬標籤 loss。
老師分數接近時不強迫 arbitrary argmax；不對不同 RL 模型的原始 Q 直接做 MSE。
先平均單個 graph 的路口 loss，再平均 graphs；sampling 對 network × flow 場景等權。
關閉通訊時自動關閉 auxiliary，避免相同輸出被重複加權。

local head 看不到鄰居訊息，對依賴鄰居的老師答案可能有不可消除的誤差，
所以輔助項預設衰減至零，而不是永久逼 local head 取代通訊。
這借用 [Deeply-Supervised Nets](https://proceedings.mlr.press/v38/lee15a.html) 的中間監督思路，
不是重現該論文的 CNN 架構或損失。

AdamW 基礎 LR 為 3e-4、gradient clipping 為 1；可選前 10% optimizer updates warmup，
其後 cosine 降到基礎 LR 的 10%。單 update 的特殊情況使用完整基礎 LR。
cosine 參考 [SGDR](https://arxiv.org/abs/1608.03983)，本版沒有 warm restart，也不是原版 SGD 設定。
`--no-lr-schedule` 恢復固定 LR；所有分量、有效 LR、auxiliary weight、gate 和耗時都有紀錄。

各版本以相同的 validation macro teacher KL 選 checkpoint，**不拿不同 loss 組合的 total loss 比大小**。
目前沒有獨立 test 評估、early stopping、自動調參或 RL fine-tuning。

## 5. 如何執行與消融

在 LibSignal 根目錄，用有 PyTorch 的環境執行。此機可使用
`/home/m153040019/Unicorn/Unicorn/.venv/bin/python`，或在 `tsc` 容器中執行。

先試較簡單的「原本通訊 + 啟發式」組合：

```bash
python -m traffic_distill_comm_plus.train --demo --epochs 8 \
  --legacy-communication --no-auxiliary-distillation --no-lr-schedule \
  --output /tmp/distill-plus-heuristic-demo
```

完整實驗組合（預設全開，並非保證較佳的推薦配置）：

```bash
python -m traffic_distill_comm_plus.train --demo --epochs 30 \
  --output /tmp/distill-plus-full-demo
```

真實資料將 `--demo` 換成 `--train train_graphs.jsonl --val val_graphs.jsonl --split-by network`。
跨 flow 用 `--split-by flow`；同一 episode 不得跨集合。超參數和老師選擇不可看最終 test。
graph JSONL 格式與收集 API 沒改，換 import 到 `traffic_distill_comm_plus` 即可。
舊版 checkpoint 不可直接由新版 policy 讀取；本次沒有自動權重遷移功能。

| 開關 | 消融用途 |
|---|---|
| `--no-heuristic` | 移除 pressure/spillback logit 偏好 |
| `--spillback-weight 0` | 只保留 queue 差，不加 occupancy penalty |
| `--legacy-communication` | 恢復第二版 post-LayerNorm 融合 |
| `--no-auxiliary-distillation` | 只監督最終輸出 |
| `--no-lr-schedule` | 固定 LR |
| `--no-communication` | 檢查鄰居訊息的增益，local auxiliary 同時關閉 |

四個新增機制全部關閉就是第二版算法的等價 control：
`--no-heuristic --legacy-communication --no-auxiliary-distillation --no-lr-schedule`。

```bash
python -m unittest discover -s traffic_distill_comm_plus -t . -v
python -m traffic_distill_comm_plus.benchmark --epochs 8 --seeds 0 1 2 \
  --ablations --output /tmp/distill-plus-ablation
```

benchmark 驗證 paired variants 的 JSONL SHA256 相同，交替執行次序並記錄 wall time。
輸出目錄必須不存在或為空，不覆寫舊實驗。新增檔案沒有掛入現有 RL 訓練工作。

## 6. 實際測試結果與判讀

2026-10-05，PyTorch 1.13 CPU、1 thread、d_model=64、batch=4 graphs，seeds=0/1/2。
每個 seed 訓練 72 個 synthetic graphs、驗證 24 個 graphs，包含人工鄰居依賴。
每 epoch 18 updates；同 seed 的各變體資料、起始 backbone、sampling 完全相同。

| 8 epochs 設定 | 平均 best teacher KL ↓ | 平均最後 epoch KL ↓ |
|---|---:|---:|
| 第二版等價 control | 0.03359 | 0.03450 |
| 只加啟發式 | 0.02867 | 0.03222 |
| 完整組合，但不用零初始化 residual | 0.02972 | 0.03246 |
| 完整組合，但固定 LR | 0.03068 | 0.03229 |
| 完整組合，但不用 auxiliary | 0.08382 | 0.08382 |
| 完整組合 | 0.08466 | 0.08466 |

延長到 30 epochs：control 平均 best KL 0.01211、最後 epoch KL 0.01519；
完整組合平均 best KL 0.01311、最後 epoch KL 0.01429。
完整組合沒有在 checkpoint 選擇指標上勝出，也沒有觀察到 wall-clock 加速。
在這組短預算裡，移除 schedule 或恢復原融合可以改善全開組合；
這顯示零 gate 與學習率排程存在需要調整的組合效應，不是證明任一方法普遍無效。

相同 seed 內的資料一致，但 seed 之間連合成資料也不同，並非固定資料下純 initialization 方差。
啟發式與合成老師都含 pressure 邏輯，存在明顯任務偏好；只有三個 seeds、沒有顯著性或獨立 test 保證。
這些結果不能換算成旅行時間改善百分比，也不能聲稱已證明跨真實 network。
詳盡數字與資料 hashes 保存在 [實驗摘要](experiments/unicorn_distillation_plus_synthetic_20261005.json)。

新套件 60 項測試在 PyTorch 1.13／2.4 通過，前兩版原有 28／37 項測試也通過。
涵蓋既有圖／collector／mask，以及冷啟動精確 local 等價、gate 第一階段梯度、
打開 gate 後雙向 attention 梯度、壓力符號與有界性、phase/movement 重排、checkpoint 與 LR 排程。
相同 seed 的 control 與第二版原始模型權重／logits 已驗證完全一致，
30-epoch 合成 checkpoint 也已重載並通過推論與 trace JSON 序列化。

## 7. 真正想超越老師或降低旅行時間，下一步需要什麼

這次的機制主要降低學習難度、調整 inductive bias，**純模仿不保證超越老師**。
真正評估應把未見 network／flow 留到閉環 CityFlow，報告 travel time、throughput、未完成車數、
排隊／回堵以及多 seeds，而非只看 teacher agreement；只看完成車輛的平均旅行時間也可能偏樂觀。

接下來較值得追加，但本次尚未實作的方向：

1. **Student-rollout 資料聚合（DAgger-style）**：讓 student 遇到自己造成的狀態，再查詢凍結老師，補上離線示範缺少的狀態。需要真正的老師 checkpoint 與可控的 collection loop。參考：[DAgger](https://proceedings.mlr.press/v15/ross11a.html)。
2. **旅行時間對齊的歷史訊息**：依 road length/speed 與歷史消息處理車流到達時間，才更接近綠波協調；不能把瞬時 attention 直接稱為綠波。
3. **有可比較回報的短程 lookahead／policy improvement**：需能複製同一 simulator state、控制隨機性且評估 joint actions，才可用來產生比老師更好的監督標籤。不能拿不同 rollout 同一秒的回報直接比較。

GA／PSO 等搜尋也可用來離線調超參數，但若每個候選都重跑交通模擬，成本可能很高；
目前先用可微的 phase 壓力引導與可解釋消融，沒有加入未經驗證的即時搜尋。
