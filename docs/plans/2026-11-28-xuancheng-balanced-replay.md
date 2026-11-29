# 下一輪訓練：同樣看過 24 種需求，改變複習方式，能否讓 Graph v3 在不同需求下更穩定？

## 研究目的

**以目前已有完整配對評估的全天 Graph v3 為基準，測試一個新方法：在訓練資料、模型和訓練預算相同時，讓模型持續複習不同時段的經驗，能否維持整體完成率，同時改善表現最弱的 flow。**

這符合你重新釐清的目標。新方法可以在部分 flow 小幅落後，也可以和原模型打平；值得保留的理由，是它在難處理的需求下更可靠。這一輪選擇驗證的優點是**跨需求穩定性**。

## 為什麼改「經驗回放」

現有 Graph v3 雖然輪流訓練 4/3 的 24 個小時，但每個路口只保留最近 **5,000 筆**訓練經驗。每回合模擬 3,600 秒，每 10 秒決策一次，約產生 **360 筆**經驗。因此，訓練到後期，記憶中大約只涵蓋最近 **14 個小時情境**。模型一天內看過所有需求，更新權重時能一起複習的需求卻少得多。[回放記憶實作](/home/m153040019/LibSignal/agent/dqn.py:27) · [既有訓練與評估規劃](/home/m153040019/LibSignal/docs/plans/2026-11-25-xuancheng-graph-v3-multiflow.md)

這裡有一個可以直接驗證的假設：**如果每次更新都能取到早尖峰、晚尖峰和離峰經驗，最後的策略可能比較不容易在某類需求下大幅退步。** 先前案例路口的 P4 選擇比例會隨 flow 明顯改變，可用來追查策略如何反應；它本身還不能證明模型發生了遺忘。[路口觀察](/home/m153040019/LibSignal/analysis/xuancheng_v3_intersection_traces/README.md)

## 訓練設計：一個基準，只新增一次完整訓練

| 條件 | 全天 Graph v3 基準 | 新方法：按需求時段回放 |
|---|---|---|
| 訓練資料與順序 | 4/3 h00–h23 依序循環，200 episodes | 完全相同的 200 回合排程 |
| 模型與預算 | 完整 Graph v3，每個路口 5,000 筆記憶 | 相同架構、reward、輸入、記憶上限、batch size 與更新次數 |
| 經驗保存 | 記憶滿時淘汰全體最舊的一筆 | 將經驗按訓練小時分組。記憶滿時，從筆數最多的一組淘汰最舊經驗；同數時選組內最舊經驗較早者 |
| 每次更新 | 從目前記憶均勻抽樣 | 將 batch 名額平均分給已有經驗的時段，餘額隨機分配；組內不重複抽樣，不足名額分給仍有樣本的組 |
| 權重 | 核對設定後重用既有第 200 episode 權重 | 從頭訓練，固定 model seed `42`、訓練 world seed `0`，取第 200 episode |

時段標籤只供訓練時存取經驗使用。部署時，兩組都依靠同樣的車道與相位觀測選擇號誌，新方法毋須知道測試資料來自哪一天、幾點。本輪評估的是「分時段保存＋均衡抽樣」的合併效果。

## 正式評估：怎樣算「差不多，但更穩」？

兩個模型各測 **6 份 flow × 5 個配對 world seeds `0–4`，共 30 次評估**。測試涵蓋訓練日的 **4/3 h20、4/3 h07**，以及其他日期的 **4/1 h04、4/1 h08、4/6 h16、4/7 h17**。兩組使用相同的需求檔、路網、模擬時間、完成率分母與評估程式。正式評估前鎖定這六份 flow 和兩份 checkpoint。

| 想知道的事 | 預先約定的判讀方式 |
|---|---|
| **整體效果是否夠接近？** | 六個 flow 等權平均，新方法的完成率比基準低 **不超過 1 個百分點**。這是本輪可接受的實務差距。 |
| **表現較弱的需求是否改善？** | 各模型分別取自己完成率最低的兩個 flow，計算兩者平均。新方法須比基準高 **至少 2 個百分點**。同時列出是哪兩個 flow，避免看不到弱點轉移。 |
| **改善是否跨模擬條件重現？** | 在每個 world seed 內重算「最低兩個 flow 的平均」，至少 **4/5 個 seeds** 改善。另外逐 flow 報告差值，標出任何下降超過 **2 個百分點**的情境。 |

若只達到第一項，結論是**完成率接近，穩定性優點尚未觀察到**。若整體接近、弱項提高，但某個 flow 明顯退步，就明列這項取捨。這比單看六個完成率的標準差更切合你的目標，因為把原本表現好的 flow 拉低，也會使標準差變小。

## 機制驗證與交付

- **先證明訓練改動確實生效。** 短跑驗證記憶上限、跨 episode 的時段歸類、抽樣筆數和 checkpoint 存讀。正式訓練每回合記錄記憶中的時段數，以及實際抽到的各時段樣本數。若完成率沒有改善，仍能判斷模型是否真的得到更均衡的複習。
- **再回到實際路口。** 對既有案例 **4/2 h08** 另做機制診斷，與正式六個 flow 分開。重看路口 `34180200000463` 的 I2 排隊車秒、各轉向綠燈秒數及實際通行。沿用 Unicorn 以轉向解讀動作的方式，檢查完成率的變化有沒有伴隨更有效的放行。[Unicorn 論文](/home/m153040019/Unicorn/Unicorn/2503.11488v2.pdf)
- **實作與紀錄。** 實作前按日期保存這份 Markdown 規劃，交付回放覆蓋紀錄、逐 flow／seed 完成率、最弱兩份需求的比較，以及路口行為摘要。兩組各一份訓練權重，因此本輪能回答的是**固定模型 seed 下跨需求的穩定性**。

## 實際執行紀錄

2026-11-28（台北時間）

| 執行項目 | 輸出目錄 | 日誌 | 模型儲存位置 |
|---|---|---|---|
| 短跑驗證（2 回合） | [批次目錄](../../data/output_data/tsc/batch/xuancheng_balanced_replay_smoke_20261128) | [批次進度](../../data/output_data/tsc/batch/xuancheng_balanced_replay_smoke_20261128/pilot.log) · [逐回合訓練](../../data/output_data/tsc/batch/xuancheng_balanced_replay_smoke_20261128/graph_v3_balanced_train/run.log) | [checkpoint 目錄](../../data/output_data/tsc/cityflow_dqn_graph_lane_max_reward_equivariant_v3/xuancheng_feature_pilot/xuancheng_balanced_replay_smoke_20261128_graph_v3_balanced_train/model) · `2_<rank>.pt`（已確認 119 份） |
| 正式訓練（200 回合） | [批次目錄](../../data/output_data/tsc/batch/xuancheng_balanced_replay_seed42_20261128) | [批次進度](../../data/output_data/tsc/batch/xuancheng_balanced_replay_seed42_20261128/pilot.log) · [逐回合訓練](../../data/output_data/tsc/batch/xuancheng_balanced_replay_seed42_20261128/graph_v3_balanced_train/run.log) · [啟動器輸出](../../data/output_data/tsc/batch/xuancheng_balanced_replay_seed42_20261128/launcher.log) | [checkpoint 目錄](../../data/output_data/tsc/cityflow_dqn_graph_lane_max_reward_equivariant_v3/xuancheng_feature_pilot/xuancheng_balanced_replay_seed42_20261128_graph_v3_balanced_train/model) · `200_<rank>.pt`（2026-11-29 已確認 119 份） |
