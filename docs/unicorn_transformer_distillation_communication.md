# 第二版：雙向 phase attention 的跨路口溝通 student

這份是獨立的 `traffic_distill_comm/`，原本 `traffic_distill/` 的本地模型保持原樣。
新版自行保存本地 encoder、資料與 loss 程式副本，不會 import 原版套件，因此可分開訓練與比較。
本地輸入的意義、老師選擇和 Q 校準仍沿用 [第一版設計](unicorn_transformer_distillation.md)。

本版回答兩個具體問題：

1. **我考慮 phase p 時，上游哪些路口的哪些 phase 會改變我的來車？**
2. **我用 phase p 放行後，會把車送到哪些路口，它們哪些 phase 能承接／疏散？**

第一個由 incoming attention 處理；第二個由 outgoing attention 回讀下游接收狀態。
每個鄰居也會以自己的 phase 為 query 讀取我送出的資訊，因此存在雙向的模型訊息交換。
attention 學的是「如何使用訊息改善老師動作的預測」，不是已量測的因果影響或最佳交通策略。

## 1. 實際新增的模組

```mermaid
flowchart TD
    S[同一時刻各路口的歷史觀測] --> L[共享本地 Transformer]
    L --> H[各路口各 phase 的 embedding]
    H --> I[本地候選機率 + 現在實際通行狀態]
    R[有向道路與共享 lane 的 phase 對應] --> U[Incoming phase attention]
    R --> D[Outgoing phase attention]
    I --> U
    I --> D
    U --> F[門控融合本地與兩方向訊息]
    D --> F
    H --> F
    F --> P[各路口合法 phase 機率]
    P --> K[與各場景 RL 老師蒸餾]
```

| 模組 | 新版的作用 |
|---|---|
| 本地 encoder | 延續 movement 特徵、時間 Transformer、movement attention、phase decoder，生成 `h[i,p]` |
| 候選 phase 意圖 | 用 student 自己的本地 logits 產生機率，表示「目前較偏向哪些候選」 |
| 現在實際 phase | 使用觀測到的 simulator phase，另加 movement 活躍比例；不混同候選意圖與已執行动作 |
| Phase-pair 關係圖 | 根據實際 source outgoing lane 與 target incoming lane 對齊 phase 語意 |
| Incoming attention | 下游 phase 查詢上游 phase 訊息，判斷來車與供給關係 |
| Outgoing attention | 上游 phase 查詢下游 phase 訊息，判斷接收／疏散與阻塞關係 |
| Edge feature encoder | 把放行／接收關係、道路尺度、共享 lane 壅塞放進 attention key 和 value |
| Null message | 學習忽略無幫助的鄰居；孤立路口不會因全 mask 而產生 NaN |
| 門控融合 | 分別調節本地決策應使用多少 incoming／outgoing 訊息 |
| Attention trace | 列出每個本地 phase 關注的鄰居、鄰居 phase、共享 lane 與權重 |

預設 `d_model=64, heads=4, temporal=1 層, movement=2 層, phase=1 層, communication_rounds=1`，
共有 **321,089 個參數**，其中本地 backbone 為 243,713。
這是模型架構，不代表有額外為每個路口訓練一套完全不同的權重：所有路口共享 policy，交換不同的狀態表示。

CoLight 提供了利用 graph attention 學習路口間資訊交換的參考；
Unicorn 提供了通用 movement／phase 表示與鄰居 state–action 關係的參考。
本版將 actor 直接擴充成雙向 candidate-phase 訊息交換，並非兩篇的完整重現。
來源：[CoLight](https://arxiv.org/abs/1905.05717)、[Unicorn](https://arxiv.org/abs/2503.11488)。

## 2. 「我影響誰／誰影響我」的關係如何建立

假設有道路 `A → B`，共享 lane 是 `L`：

- A 的 phase p 若有 movement 結束在 L，就能把車放入這條路。
- B 的 phase q 若有 movement 從 L 開始，就能疏散這條路。
- 這形成 `(A,p) → (B,q)` 的有向 phase 關係。

不使用「座標上最近 K 個路口」或固定鄰居欄位，也不把 phase index 當作全城市共用動作。
直接連接的平行道路會合併為唯一共享 lane 集合，再計算各 phase pair 的比例。

每條 phase-pair edge 的 8 個特徵依序為：

| 特徵 | 定義 |
|---|---|
| source release fraction | 共享 lanes 中，來源 phase 能放入車輛的比例 |
| target drain fraction | 共享 lanes 中，目的 phase 能疏散車輛的比例 |
| joint fraction | 同時被來源放入且被目的疏散的共享 lane 比例 |
| length | 共享 lanes 平均長度 / 100 m |
| speed | 共享 lanes 平均速限 / 15 m/s |
| lane count | 唯一共享 lane 數 / 10 |
| occupancy | 共享 lanes 的平均 occupancy proxy |
| queue | 共享 lanes 的平均排隊車數／storage capacity |

**只要 source release 或 target drain 有一個非零，就保留配對。**
因此「A 放行、B 的候選 phase 不疏散該 lane」仍是重要的阻塞情況；
「A 暫不送車、B 正在疏散」也保留。
兩者皆零的 phase pair 不建立直接 edge；這不表示不存在更長時間或多跳的間接影響。

目前只建立**直接相連的受控路口**之間的 edges。
若兩個受控路口中間隔著 uncontrolled junction，尚未沿路追蹤把它們接成鄰居。
多輪 attention 可以沿已建立的受控節點圖多跳傳訊，但不會自動補上缺失的道路路徑。

## 3. Attention 計算的內容

每個候選 phase 的 message token 包含本地 embedding，以及四個輔助訊號：

`[student候選機率, 該phase對应movements現在活躍比例, 是否為現在實際phase, 實際phase是否已知]`。

候選機率來自 student 本身。它不是老師的答案，也不是尚未決策的鄰居未來 action。
clearance／黃燈不在 candidate 列表時，exact-current mask 可以全 false，但 known flag 保持 true。

單一方向、單一 attention head 可以概括為：

\[
s_{r\leftarrow u}=
\frac{Q(h_r)^\top[K(h_u)+\phi_K(e_{u,r})]}{\sqrt{d_h}}
+\log\max(\pi_u,\epsilon),
\quad
\alpha_{r\leftarrow u}=\operatorname{softmax}_{u\cup\{\varnothing\}}(s).
\]

\[
m_r=\sum_u\alpha_{r\leftarrow u}\,[V(h_u)+\phi_V(e_{u,r})].
\]

incoming 的 receiver r 是道路下游 phase，sender u 是上游 phase；
outgoing 的 receiver r 是本地上游 phase，sender u 是下游承接 phase。
兩個方向各有自己的參數。候選機率 prior 用來降低「phase 數較多的鄰居自然取得較多總權重」的偏差。
null token 的 value 為零，允許模型選擇不接收鄰居訊息。

門控融合本地、incoming、outgoing，經共享 head 評分，再套用合法 phase mask。
所有路口先產生本輪 tokens，才同步更新；預設一輪只能使用一跳鄰居，
`--communication-rounds 2` 才能使用兩跳資訊。沒有依路口遍歷順序逐個偷讀更新後的未來動作。

圖 attention 使用 edge 索引與 grouped softmax，主要訊息計算為 `O(E × d)`；
不建立全城市所有 phase 的 dense attention 矩陣。
E 仍可能隨相鄰路口 phase 數乘積增加；本地 movement attention 的成本也仍存在。

## 4. Loss 如何訓練這個溝通機制

仍使用第一版的校準後 masked KL + gated CE：

\[
\mathcal L_i=\tau^2\mathrm{KL}(p_{T,i}^{\tau}\Vert p_{S,i}^{\tau})
+0.2\,g_i\,\mathrm{CE}(a^*_{T,i},p_{S,i}^{1}),\qquad \tau=2.
\]

只有 action 標籤時改用普通 CE。整個流程可微分，梯度會經由 phase head 回到
incoming／outgoing attention、edge encoder、intent 與本地 Transformer。
沒有額外捏造「真正的 phase 影響大小」監督標籤。

每個 minibatch 包含完整 graph snapshots；先平均同一 graph 的路口 loss，再平均 graph：

\[
\mathcal L_{batch}=\frac1{|B|}\sum_{G\in B}\frac1{|V_G|}\sum_{i\in V_G}\mathcal L_i.
\]

再搭配 network × flow 等權抽樣，避免大 network 只因路口多就主導所有梯度。
不同老師 Q 仍要固定尺度校準，老師選擇仍要依共同驗證指標。
若老師標籤缺少協調訊號，單純加上 attention 並不保證會學出有用的溝通。

## 5. 新的資料單位：整張同步快照

新版一行 JSONL 是一個 network 在同一決策時刻的完整 snapshot：

```text
{
  feature_schema: "unicorn_cityflow_phase_comm_v1",
  network_id, flow_id, episode_id, step,
  nodes: [各路口的舊版輸入 + intersection_id + teachers],
  edges: [{source, target, source_phase, target_phase, features[8], lanes}]
}
```

各 node 的輸入 schema 仍是 `unicorn_cityflow_proxy_v1`。
node／phase 的 index 只用於連接與對齊，不當作 embedding 特徵。
同一 batch 可以含多張快照；collator 會調整 node offsets，模型會拒絕跨 graph edges。
資料驗證檢查 episode、step 和已提供的 simulator_time 一致，禁止混用不同時刻的鄰居狀態。

不能只把舊版分散的單路口 samples 隨機組在一起。
若舊資料沒有完整的相同時刻觀測及可重建的道路／lane 對應，應重新收集。

## 6. 執行与比較

從 `LibSignal` 根目錄執行，使用已安裝 PyTorch 的 Python：

```bash
python -m unittest discover -s traffic_distill_comm -t . -v

python -m traffic_distill_comm.train --demo \
  --output data/output_data/tsc/distill_comm_demo_v1

python -m traffic_distill_comm.train --demo --no-communication \
  --output data/output_data/tsc/distill_comm_local_ablation_v1
```

本主機的可用 interpreter 為 `/home/m153040019/Unicorn/Unicorn/.venv/bin/python`。
也可用目前的容器，例如：

```bash
docker exec -w /DaRL/LibSignal tsc python -m traffic_distill_comm.train \
  --demo --output data/output_data/tsc/distill_comm_demo_v1
```

demo 是人工產生、標籤依賴鄰居需求的 chain graphs，僅測試 pipeline；預設 3 epochs。
輸出目錄必須不存在或為空；會保存 `best.pt`、`config.json`、`metrics.json` 和 synthetic JSONL。
兩個比較實驗使用同一 seed／資料／epoch 數／teacher 選擇，才能合理判斷 communication 模組的效果。
`--no-communication` 使用完全相同的本地 backbone；通訊模組停止參與預測。

真實資料訓練：

```bash
python -m traffic_distill_comm.train \
  --train data/distillation_comm/train.jsonl \
  --val data/distillation_comm/val.jsonl \
  --split-by network --teacher-mode best --batch-size 4 \
  --communication-rounds 1 --epochs 20 \
  --output data/output_data/tsc/distill_comm_real_v1
```

`batch-size` 現在計算 **graph snapshots**，不再是單路口個數。
驗證指標先平均路口，再平均 snapshot，最後對 network × flow 等權平均。
checkpoint 選擇用 teacher KL；未將其當作交通效率指標。

## 7. 收集與推論介面

收集流程沿用原本的已載入老師，僅更換 adapter／collector：

```python
from traffic_distill_comm.cityflow import CommunicationAdapter
from traffic_distill_comm.collector import AtomicJSONLWriter, GraphDecisionCollector

adapter = CommunicationAdapter(world, history_length=4, action_interval_seconds=10)
with AtomicJSONLWriter("data/distillation_comm/run0.jsonl") as writer:
    collector = GraphDecisionCollector(adapter, writer, network_id="xuancheng",
                                      flow_id="0403h00_odr", episode_id="teacher0_seed0_run0")
    # query_teachers(iid, observation) 回傳與原版相同的老師格式，且不得推進 world。
    graph = collector.capture(step=0, teacher_query=query_teachers)
    # 然後由既有 collection loop 執行 behavior teacher 的 joint action。
```

每個 graph 的所有老師查詢都完成並對齊後，才會写一行；callback 若推進時間或更改 phase／phase time，會拒絕寫入。
原版的 DQN／PressLight query helper 也複製在新版 collector 裡。
CoLight 仍需以整圖 query 的自訂 callback 提供各路口對應結果；guard 老師需使用 final selected action。

推論與查看 phase 注意力：

```python
from traffic_distill_comm.cityflow import CommunicationAdapter
from traffic_distill_comm.policy import CommunicationPolicy

adapter = CommunicationAdapter(world, history_length=4, action_interval_seconds=10)
policy = CommunicationPolicy.from_checkpoint("data/output_data/tsc/distill_comm_real_v1/best.pt", adapter)
policy.reset()  # 每次 world reset／新 episode 清除 history
result = policy.act(step=0, return_attention=True, top_k=3)
actions = result["actions"]                 # intersection_id -> local action index
phase_traces = result["communication"]["phases"]
for _ in range(10):
    world.step([actions[iid] for iid in world.intersection_ids])
```

每個 phase trace 有：

- `incoming`：來源路口／phase、共享 lanes、平均 head attention。
- `outgoing`：接收路口／phase、共享 lanes、平均 head attention。
- `source_release_fraction / target_drain_fraction / joint_fraction`：結構上的服務關係。
- `initial_local_probability / final_probability`：溝通前後的 student phase 機率。
- `incoming_null_attention / outgoing_null_attention`：各方向忽略鄰居的權重。

每個方向的所有 edge 權重加 null 才總和為 1。`top_k` 只是截短顯示，不重新正規化。
多輪溝通時 trace 顯示最後一輪；初始 local probability 仍是第一輪之前的分布。
attention 大不代表「多放 10 秒就會導致多少壅塞」；後者需要分支模擬、干預或其他因果驗證。

## 8. 已驗證與尚未完成的範圍

37 項新測試涵蓋 phase／movement／路口重新排序、edge offsets、snapshot 隔離、雙方向梯度、
mask／all-red／單合法 phase、null 正規化、單輪一跳／兩輪兩跳、teacher 答案不進入推論、
collector 同步性、graph loss 等權，以及 checkpoint 重載與 trace。

已在實際 CityFlow、獨立暫存設定且關閉 replay 的短程檢查中測通：

- 119 個受控路口，movement 2～73、phase 1～8。
- 84 組直接相鄰受控路口的有向關係，3,531 條 phase-pair edges。
- 模型推論、attention trace 可 JSON 序列化，以及 10 個 simulation steps 後的新快照。
- 合成 demonstration 的訓練與關閉 communication 的訓練都可執行。

這些是功能驗證，尚未以你的真實 RL demonstrations 訓練或證明跨 network 交通效果。
目前在單一程序內模擬同步傳遞 embedding；尚未實作分散式通訊傳輸、延遲／丟包策略。
道路長度雖是 edge 特徵，但尚未做車輛旅行時間對齊，因此不能直接宣稱綠波協調。
是否更有效，應以完整未見 flow／network 的閉環 travel time、throughput、queue、spillback 和多 seeds 比較。
