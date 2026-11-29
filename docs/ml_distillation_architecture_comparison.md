# 五個共享 traffic policy 版本：架構、訓練差異與改進路線

本文件記錄 LibSignal 目前五個共享 traffic policy 版本：

1. `traffic_distill/`：原始本地 Transformer 蒸餾模型。
2. `traffic_distill_comm/`：加入雙向 phase-to-phase 鄰居溝通的模型。
3. `traffic_distill_comm_plus/`：在第二版上加上可關閉的壓力／回堵先驗與訓練穩定化機制。
4. `traffic_distill_comm_stable/`：從第二版衍生、保持模型架構不變，專門處理已觀察到的過擬合與跨場景選模問題。
5. `traffic_distill_comm_hybrid/`：從第四版衍生，以 V4 EMA actor 初始化，再用 student-controlled CityFlow 的 PPO/MAPPO 做閉環 fine-tuning。

V1–V4 的共同研究問題是：將各 network × flow 上已訓練的 RL policy（目前的實驗是固定 epoch-200 DQN）轉成同一個可處理不同路口形狀、不同 phase 數量與不同網路拓樸的 student。V5 則把 V4 student 當作 actor 初始化，開始真正以閉環交通 reward 更新 policy；因此 V5 是 **distillation + online RL 的 hybrid fine-tuning**，不是另一個純行為蒸餾版本。五版都不保證超過 teacher。

> 關鍵名詞：本文件中的「跨 network」指輸入與架構可接受不同網路；是否真的泛化，必須用完全未參與訓練的 network、flow、OD 與 seed 的閉環 CityFlow 評估證明。

---

## 1. 五版總覽

| 面向 | V1：`traffic_distill` | V2：`traffic_distill_comm` | V3：`traffic_distill_comm_plus` | V4：`traffic_distill_comm_stable` | V5：`traffic_distill_comm_hybrid` |
|---|---|---|---|---|---|
| 學習單位 | 一個路口、一次決策 | 一張 network graph snapshot、一次決策 | 同 V2 | 同 V2 | student-controlled graph trajectory |
| 路口本地 encoder | movement × temporal/phase Transformer | 同 V1（複製本地 encoder） | 同 V2 | **直接沿用 V2** | V4 EMA actor 初始化 |
| 路口間訊息 | 無 | 實體道路連接的雙向 phase attention | 同 V2，但以零初始化 residual 控制訊息強度 | **直接沿用 V2** | 同 V4 actor；另有 centralized graph critic |
| edge 語意 | 不適用 | source phase → target phase 的共享 lane 關係 | 同 V2 | 同 V2 | actor 同 V2；critic 依 `graph_index` pool 全圖 local latents，不直接用 edge |
| 啟發式交通先驗 | 無 | 無 | 可學習的 queue／downstream occupancy logit residual | 無；不預設混入尚未證實的 heuristic | 無硬編碼 phase 策略；以 completion-aware reward fine-tune |
| 主要訓練法 | supervised distillation | supervised graph distillation | V2 + auxiliary/schedule | 穩定化 supervised distillation | PPO/MAPPO + centralized critic + annealed teacher CE |
| 訓練穩定化 | AdamW、dropout、gradient clip | 同 V1、graph-balanced loss | local auxiliary loss decay + warmup/cosine LR | 無放回場景輪替、label smoothing、EMA、plateau LR、robust selection、early stop | V4 EMA warm start、clipped policy update、GAE、teacher regularization、actor/critic 梯度隔離、完整 horizon/action 稽核、完整狀態 checkpoint（尚未驗證 resume） |
| 部署內容 | student | communication student | communication student | EMA communication student | **只需 actor**；不需 critic 或 teacher |
| 可使用的資料格式 | 每行一個 junction decision | 每行一個完整同步 graph | 與 V2 相同 | 與 V2 相同，可直接重用 JSONL | online CityFlow rollout；same-state teacher label 可沿用 graph schema |
| 已完成真實訓練 | 是 | 是 | 否 | 否；目前完成程式與 synthetic smoke | 否；目前不得宣稱效果 |
| 已有真實閉環 CityFlow 比較 | V1 有 hz4x4 對照 | Cologne、HZ4x4、Xuancheng 已測 | 尚無 | 尚無，需和 V2 同資料 A/B test | 僅完成短 horizon 管線 smoke；尚無正式效果比較 |

五版都共享下列原則：

- **共享參數，而非每個路口一套模型。**不同路口只輸入不同的 movement、phase 與圖結構。
- **沒有 network ID、intersection ID 或 phase ID embedding。**這些 ID 只做對齊、執行與資料驗證，避免模型直接背記地圖編號。
- **phase 數與 movement 數可變。**padding 與 legal-action mask 避免把不同圖硬塞進固定 action space。
- **teacher 答案不會當作 actor 推論輸入。**V1–V4 訓練時 teacher 只提供 label；V5 可在 training rollout 同狀態查詢 teacher 作 regularization，但部署 actor 時仍不載入 DQN。
- **驗證與最終測試不可混用。**V1–V3 使用 validation macro teacher KL；V4 加入 worst-scenario guard；V5 必須用獨立 closed-loop validation 選 checkpoint。所有 offline 指標都不能替代 final test 的 travel time、完成率、queue 或 spillback。

---

## 2. 共同資料與 teacher 蒸餾流程

```mermaid
flowchart LR
    A[各 network / flow 的 RL teacher] --> B[同一 CityFlow state 查詢 teacher action/Q]
    W[CityFlow World
lane count / queue / phase] --> C[通用 movement/phase 表示]
    B --> D[masked KL + gated hard CE]
    C --> E[V1 local student]
    C --> F[V2/V3/V4 synchronized graph student]
    E --> D
    F --> D
    D --> G[validation KL 選 best checkpoint]
    G --> H[閉環 CityFlow 評估]
    G --> I[V5 EMA actor 初始化]
    I --> J[student-controlled CityFlow rollout]
    J --> K[PPO/MAPPO + centralized graph critic]
    B -. training only same-state CE .-> K
    K --> L[獨立 closed-loop validation / final test]
```

### 2.1 輸入的共同語意

每個受控路口以 `M` 個 lane-link movement 與 `P` 個候選 phase 表示；一個 movement 是「incoming lane → outgoing lane」，不是固定方向編號。每個樣本保留最多 `H=4` 次決策的歷史。

| 張量／欄位 | 形狀 | 內容 |
|---|---:|---|
| `states` | `H × M × 8` | 每個 movement 的動態交通特徵 |
| `movement_static` | `M × 4` | 進/出 lane 長度與速限的正規化物理特徵 |
| `phase_movements` | `P × M` | 每個候選 phase 可服務的 movements incidence matrix |
| `phase_mask` | `P` | 本次可合法選擇的 local actions |
| `topology` | `7` | 進/出道路尺度、lane 數與 movement 數 |
| `context` | `2` | 當前 phase 已持續時間、決策間隔 |
| `phase_ids` | `P` | CityFlow phase 對齊與執行用 metadata，不餵入模型 |

`states` 的八個動態通道是：

1. movement 在目前真實 simulator phase 是否被放行；
2. incoming lane queue / storage capacity；
3. outgoing lane queue / storage capacity；
4. incoming lane moving vehicle / capacity；
5. outgoing lane moving vehicle / capacity；
6. incoming lane occupancy proxy；
7. outgoing lane occupancy proxy；
8. outgoing lane 下游是否連到受控號誌的靜態旗標。

目前的 CityFlow 觀測限制也要保留：queue/count 是整條 lane 的量，共享轉向 lane 會出現在多個 movement；occupancy 是 `vehicle_count × 5 m / lane_length` 的 proxy，並不是 detector occupancy。因此任何「turn demand」或「spillback 已精確量測」的說法都不能由這些欄位直接推出。

### 2.2 Teacher label 與 loss

目前實驗使用每個路口對應的固定 DQN checkpoint，以 greedy action 執行 rollout。教師輸出被記成 action-only label；通用 trainer 同時支援校準後 Q 或 policy teacher：

\[
\mathcal L = \tau^2\operatorname{KL}(p_T^\tau \parallel p_S^\tau)
+ \lambda_{CE} g(s)\operatorname{CE}(a_T^*, p_S),
\]

其中：

- 只在合法 phase 上計算 softmax 與 loss；
- `\tau=2` 預設用於 soft distribution；
- `g(s)` 在 teacher top-1 與 top-2 的差距超過 `hard_margin=0.05` 時才啟動 hard CE；
- action-only label 則使用一般 CE，不虛構不存在的 Q distribution；
- Q teacher 必須先以固定校準尺度處理，不可直接把不同 reward 定義的 raw Q 混合。

V1 對每個 local junction sample 平均。V2/V3/V4 先平均同一 graph snapshot 中的 junction losses，再平均 graphs，避免大型路網只因路口多而完全主導梯度。V2/V3 使用 inverse-count replacement sampler；V4 改成 scenario round-robin 並在每個 epoch 無放回看完每張 snapshot。

V5 不再只最小化上述 imitation loss。它以 V4 EMA actor 初始化後，主要梯度來自 student 自己控制 CityFlow 所產生的 PPO/MAPPO objective；teacher CE 是會退火的 training-only regularizer，而 centralized critic 只用於估計 advantage。完整公式與 reward 定義見第 7 節。

---

## 3. V1：原始本地 Transformer `traffic_distill`

### 3.1 架構

```mermaid
flowchart TD
    A[states H x M x 8] --> B[State MLP + geometry projection]
    C[movement_static M x 4] --> B
    D[topology + context] --> E[Context embedding]
    B --> F[Temporal Transformer
每個 movement 的歷史]
    F --> G[Spatial movement Transformer
同一路口 movement 互動]
    E --> G
    G --> H[每個 phase：
服務 movement pool + 未服務 movement pool]
    I[phase_movements P x M] --> H
    H --> J[Phase decoder
self-attention + movement cross-attention]
    G --> J
    J --> K[shared scalar phase score]
    K --> L[legal phase mask]
```

預設超參數：`d_model=64`、`nhead=4`、temporal transformer 1 層、movement spatial transformer 2 層、phase decoder 1 層、dropout 0.1。

### 3.2 各元件在做什麼

| 元件 | 做法 | 解決的問題 |
|---|---|---|
| State MLP | 8 維動態 movement 特徵投影至 64 維 | 讓模型讀取 queue、moving、occupancy、現行綠燈等狀態 |
| Geometry projection | 4 維 lane 靜態特徵投影 | 同樣的車數在短 lane/長 lane 的飽和程度不同 |
| Temporal Transformer | 每一 movement 沿歷史時間序列 self-attention | 分辨短暫波動與持續累積壅塞 |
| Spatial movement Transformer | 同一路口不同 movements 彼此 attention | 學習 competing movements、相同出口與局部衝突 |
| Active/inactive pooling | 對一個 phase 分別平均它服務與未服務的 movements，再加入數量 | phase 在不同 network 的 index 可不同，但其服務語意可以比較 |
| Phase decoder | candidate phases 彼此比較，並 cross-attend movement representation | 直接輸出「這個 phase 在當前狀態是否合適」 |
| Shared score head | 每個 phase 都由同一個 scalar head 打分 | 支援不同 `P`，不把全圖強迫成固定 4/8-class classifier |

### 3.3 V1 的優點與限制

**優點**

- 對 movement permutation invariant、對 phase permutation equivariant；非常適合作為跨路口的乾淨 baseline。
- 資料與計算最小：可把每個路口視為一筆獨立監督樣本。
- 已有完整 300-epoch 真實訓練與 hz4x4 閉環實測。

**限制**

- 沒有在模型內直接讀取上游/下游受控路口的當前狀態或候選 phase。
- 下游是否受控只是一個靜態 0/1 特徵，不知道下游目前是放行、排空還是阻塞。
- 獨立 sample 訓練無法表示 joint signal coordination；模仿的 DQN 如果原本缺少協調，student 不會自動創造協調。
- 現有 300-epoch 結果顯示 train loss 繼續下降、validation KL 在 epoch 2 後惡化，代表資料量／多樣性與 regularization 仍不足。

### 3.4 已觀察到的真實結果

原始模型在 `distill_dqn_original_cityflow_300ep_20261005_run1` 的最佳 validation KL 出現在 epoch 2：

| 指標 | epoch 2 best | epoch 300 |
|---|---:|---:|
| train loss | 1.058 | 0.117 |
| validation macro teacher KL ↓ | **0.973** | 3.641 |
| validation action agreement ↑ | 64.51% | 70.08% |

這表示只看 action agreement 會掩蓋 soft policy distribution 的過擬合；目前部署應使用 `best.pt`，不應使用最後 epoch。

在相同 hz4x4、seed 2、3,600 秒閉環 CityFlow 下：

| Controller | travel time ↓ | completion rate ↑ |
|---|---:|---:|
| DQN teacher | 321.62 s | 91.85% |
| MaxPressure | 365.06 s | 90.75% |
| V1 student best checkpoint | 412.89 s | 88.80% |
| FixedTime | 575.56 s | 81.19% |

因此目前 V1 已優於 FixedTime，但尚未追上 teacher 或 MaxPressure；不能宣稱已成功把 DQN 的閉環策略完整轉移。

---

## 4. V2：雙向 phase communication `traffic_distill_comm`

### 4.1 為什麼資料單位必須改成 graph snapshot

V2 問的不是只有「本路口哪個 phase 好」，還包括：

1. 我若考慮 phase `p`，上游哪個路口的哪個 phase 會改變我的來車？
2. 我若用 phase `p` 放行，下游哪個 phase 能承接或疏散我的車流？

所以一行 JSONL 必須是同一 network、同一 episode、同一 decision instant 的完整 graph：

```text
network snapshot
├─ nodes: 每一個受控路口的 V1 local input + teacher labels
└─ edges: source node, target node, source phase, target phase, edge features
```

不能把舊 V1 JSONL 中不同時刻、不同 episode 的路口任意拼成鄰居；那會讓模型讀到不可能同時存在的交通狀態，產生資料洩漏或假協調。

### 4.2 phase-pair edge 的建構

對一條受控道路 `A → B` 的共享 lane：

- `A` 的 phase `p` 若能把車送入此 lane，則有 source release 關係；
- `B` 的 phase `q` 若能從此 lane 疏散車，則有 target drain 關係；
- 因此建立有向 `(A,p) → (B,q)` edge。

每個 phase-pair edge 有 8 維特徵：

| index | edge feature |
|---:|---|
| 0 | source phase 對共享 lanes 的 release fraction |
| 1 | target phase 對共享 lanes 的 drain fraction |
| 2 | 兩者的 joint fraction |
| 3 | 共享 lane 平均長度 / 100 m |
| 4 | 共享 lane 平均速限 / 15 m/s |
| 5 | 唯一共享 lane 數 / 10 |
| 6 | 共享 lane occupancy proxy |
| 7 | 共享 lane queue / storage capacity |

只要 release 或 drain 其中之一非零就保留 edge，因此模型能知道「我送車但下游不疏散」這種可能造成回堵的組合。V2 目前只連直接相鄰的受控路口；若中間有 uncontrolled junction，並不會自動沿道路補上多跳關係。

### 4.3 架構

```mermaid
flowchart TD
    A[完整 graph snapshot] --> B[V1 shared local encoder]
    B --> C[每個 node、每個 candidate phase embedding h_i,p]
    C --> D[local phase logits / candidate intent]
    E[phase-pair edges + 8D edge features] --> F[Incoming directional attention]
    E --> G[Outgoing directional attention]
    D --> F
    D --> G
    F --> H[gate_in]
    G --> I[gate_out]
    C --> J[phase + gated messages]
    H --> J
    I --> J
    J --> K[shared phase scorer + legal mask]
```

每個候選 phase token 除了本地 embedding 外，還加入四個非 teacher 的訊號：

1. 本地 student 自己的 candidate probability；
2. 該 phase 對應 movements 現在的 active fraction；
3. 是否剛好是目前真實 simulator phase；
4. simulator 的 current phase 是否可辨識。

這些訊號不是鄰居未來選的 action，也不是 teacher 答案，因此部署時可取得。

### 4.4 兩個方向的 attention

| attention | receiver query | sender message | 控制上代表的問題 |
|---|---|---|---|
| Incoming | 下游 phase `(B,q)` | 上游 phase `(A,p)` | 上游是否會提供來車、我的 phase 是否能準備處理 |
| Outgoing | 上游 phase `(A,p)` | 下游 phase `(B,q)` | 我放車後，下游是否可接收／疏散、是否可能增加 spillback |

attention score 同時使用 phase embedding、edge feature，以及 sender candidate probability 的 log prior。每個 receiver/head 有一個可選的 **null message**；因此孤立路口或無用鄰居可學習忽略訊息，避免 all-masked attention 的 NaN。attention 權重加上 null weight 才總和為 1。

兩個方向的 message 經 gate 融合：

\[
\Delta = g_{in}\odot m_{in} + g_{out}\odot m_{out},
\qquad h' = \operatorname{LayerNorm}(h + \operatorname{Dropout}(\Delta)).
\]

預設一輪 communication，只能讀一跳鄰居；`communication_rounds=2` 才能讓資訊沿現有圖再傳一跳。每一輪都同步使用更新前的所有 node token，不會依 iteration order 偷讀某個路口更新後的未來動作。

### 4.5 V2 的優點與風險

**新增能力**

- 對同一個候選 phase，能讀取實體相連路口的不同候選 phase，而非只讀固定大小的相鄰向量。
- 可由 trace 檢視 incoming/outgoing attention、shared lanes、null attention 與本地/最終 phase probability。
- 同一 V2 graph JSONL 可供 V3 使用，因此能做較乾淨的架構消融。

**風險與限制**

- attention 權重是「幫助預測 DQN teacher action 的學習相關性」，不是因果影響、不是綠波協調證明。
- DQN teacher labels 若本身主要是 local decision，communication 可能沒有可學的額外訊息。
- phase-pair edges 會隨鄰居數與 phase 數成長，資料量、CPU/RAM 與訓練時間大於 V1。
- 即使 graph validation KL 較低，也必須做 closed-loop CityFlow；多路口的 action error 會互相放大。

### 4.6 已完成訓練所揭露的問題

最新 teacher 的正式 run `distill_dqn_comm_cityflow_latest_teachers_300ep_20261007_run1` 使用 Cologne、HZ4x4、Xuancheng，共 720 個 train graph snapshots 與 252 個 validation snapshots。最佳 macro teacher KL 出現在 epoch 42，而不是 epoch 300：

| 指標 | epoch 42 best | epoch 300 |
|---|---:|---:|
| train loss | 0.7001 | **0.0423** |
| validation macro teacher KL ↓ | **0.7736** | 2.9675 |
| validation action agreement ↑ | 75.83% | 77.23% |
| Cologne KL ↓ | **0.7716** | 4.4523 |
| HZ4x4 KL ↓ | **1.0721** | 4.1659 |
| Xuancheng KL ↓ | 0.4771 | **0.2842** |

後期 agreement 幾乎沒有變好，但錯誤 action 的機率愈來愈自信，使 KL 約變成 best 的 3.84 倍；同時各 network 的最佳 epoch 不一致，表示單一 macro 平均會掩蓋場景間的學習速度與負遷移。這正是 V4 採 EMA、worst-scenario guard 與 early stopping 的直接動機。

epoch-42 `best.pt` 在 seed 2 的閉環結果為：Cologne 99.15%／51.58 秒、HZ4x4 82.03%／486.81 秒、Xuancheng 92.24%／298.22 秒（完成率／完成車平均 travel time）。這證明 checkpoint 可以執行，但 HZ4x4 與 Xuancheng 仍落後各自 DQN teacher；offline imitation metric 仍不能取代閉環選模。

---

## 5. V3：增強 communication `traffic_distill_comm_plus`

V3 不改變 V2 的 graph schema、local backbone 或雙向 attention 的基本語意，而是加入四個可獨立關閉的設計。它是實作完成的研究變體，不是「已證明較佳」的正式版本。

### 5.1 新增一：pressure/spillback logit prior

V3 只從最後一個有效 frame 讀取現有輸入，先形成每個 movement 的有界偏好：

\[
r_m = \operatorname{clip}(q_{in,m}-q_{out,m}-\beta q_{in,m}o_{out,m},-2,2).
\]

phase 的 hint 是它所服務 movements 的平均，再只在合法 phase 間中心化並正規化。最終分數是：

\[
z_p = z_{neural,p} + 2\tanh(w_{heuristic})H_p.
\]

其中 `β=0.5` 預設，`w_heuristic` 可學習，初始有效 scale 為 0.1，範圍有界。它的作用是提供「上游 queue 多可考慮服務、下游 queue/occupancy 高少繼續送車」的初始偏好；它**不是**強制 max-pressure，也沒有 spillback 安全保證。

### 5.2 新增二：零初始化 residual communication

V2 的 communication 一開始就經 LayerNorm 改寫本地 phase representation。V3 改為：

\[
h' = h + \tanh(a_r)\operatorname{Dropout}(\Delta_r), \qquad a_r(0)=0.
\]

因此在初始化時 communication path 對輸出是 identity；模型先學「要不要用第 r 輪訊息」，再逐漸學 attention/gate。好處是本地模型不會在起始就被隨機 message 扰動；代價是初期 attention 分支梯度較弱，短訓練下可能更慢。

### 5.3 新增三：衰減 local auxiliary distillation

V3 同時對 final logits 與 communication 前 local logits 做 teacher distillation：

\[
L = D(z_{final}) + \lambda(t)D(z_{local}),
\qquad \lambda(t): 0.3 \rightarrow 0.
\]

用途是讓 backbone 在訓練初期獲得直接監督，減少所有梯度都要穿過 message path；之後權重線性衰減到零，避免永遠強迫 local representation 解出原本需要鄰居訊息的決策。關閉 communication 時 auxiliary 也會自動關閉，避免對同一個 logit 重複加 loss。

### 5.4 新增四：warmup + cosine LR

AdamW 基準 LR 為 `3e-4`。預設前 10% optimizer updates linear warmup，後續 cosine decay 到初始 LR 的 10%。目標是減少早期不穩定更新、讓後期 checkpoint 更穩定；並不是已證明能加速這個任務的事實。

### 5.5 V3 的完整流程

```mermaid
flowchart LR
    A[V2 graph snapshot] --> B[V1 local Transformer]
    B --> C[local neural logits]
    A --> D[bounded pressure/spillback prior]
    C --> E[local logits + heuristic]
    D --> E
    E --> F[phase intent + bidirectional attention]
    F --> G[zero-init residual communication gate]
    G --> H[final logits + heuristic]
    E --> I[decaying local auxiliary loss]
    H --> J[main teacher distillation loss]
```

### 5.6 V3 的消融開關

| 開關 | 意義 |
|---|---|
| `--no-heuristic` | 去除 pressure/spillback logit prior |
| `--spillback-weight 0` | 只保留 queue 差，不使用 occupancy penalty |
| `--legacy-communication` | 恢復 V2 的 post-LayerNorm 融合 |
| `--no-auxiliary-distillation` | 不監督 local logits |
| `--no-lr-schedule` | 固定 LR，和 V2 對照 |
| `--no-communication` | 僅 local backbone，也自動關閉 auxiliary |

將 `--no-heuristic --legacy-communication --no-auxiliary-distillation --no-lr-schedule` 全部打開，等價於 V2 的主要計算流程，適合做 paired comparison。

### 5.7 V3 已知實驗訊號

在 synthetic graph、3 seeds、8 epochs 的開發測試中：V2 等價 control 的平均 best teacher KL 是 0.03359，只加 heuristic 是 0.02867，但全開 V3 是 0.08466；30 epochs 全開也未勝過 control。這只能說明各新增模組可能互相干擾，不能推論真實 CityFlow 或真實 RL teacher 的效果。

因此 V3 的建議不是「直接全開」，而是先用同一份真實 graph data 做下列最小消融：

1. V2 baseline；
2. V2 + heuristic；
3. V2 + residual communication；
4. V2 + auxiliary loss；
5. V2 + LR schedule；
6. 全開 V3。

每組至少多 seed，全部以相同 train/val/test split、teacher、更新步數與 closed-loop evaluation 比較。

---

## 6. V4：穩定訓練版 `traffic_distill_comm_stable`

### 6.1 版本來源與設計取捨

V4 **直接從 V2 `traffic_distill_comm` 衍生**，不是從 V3 全開版本衍生。原因是 V2 已有真實 300-epoch 與三張圖的閉環結果，可明確看到 epoch 42 後的過擬合；V3 全開目前只有 synthetic correctness/ablation，且沒有優於 V2-equivalent control。

實作上，V4 有獨立的 trainer、dataset、checkpoint、CityFlow entrypoint 與 policy provenance check；未修改的 neural model／adapter／loss 基元則直接 import V2，而不是複製出另一套可能逐漸漂移的同名程式。這也表示 V4 不是完全 vendored snapshot：每次 run 的 `config.json` 會記錄 V2 與 V4 所有非測試 Python source 的 SHA-256；重現 checkpoint 時必須使用相符 source hash，後續修改 V2 不可假設自動與舊 V4 run 相容。

這一版刻意把「模型表示能力」固定住，只改訓練與 checkpoint selection，讓後續能用完全相同的 V2 JSONL 做受控 A/B test：

| 保持不變 | V4 修改 |
|---|---|
| V2 `unicorn_cityflow_phase_comm_v1` graph schema | scenario round-robin、每 epoch 無放回取樣 |
| 相同 JSONL record 格式 | indexed lazy reader，只把 offsets／split metadata 常駐 RAM |
| V1 local temporal/spatial/phase Transformer | hard-action train-only label smoothing |
| incoming/outgoing phase-pair attention 與 null message | AdamW 對 bias／normalization vector 不做 weight decay |
| V2 communication fusion 與參數量 | EMA 權重同時做 validation 與部署 |
| junction → graph 的 loss reduction | validation plateau 降 LR、relative-delta early stopping |
| 原始 validation target 與 raw 指標 | 依各 scenario 初始 loss 正規化後的 mean + worst robust selection |
| CityFlow observation 與 policy action API | atomic best／last 與 top-k offline candidates |

V3 的 pressure/spillback heuristic、zero-init communication、local auxiliary loss 與固定 warmup/cosine **沒有成為 V4 預設**。這不是認定它們無效，而是避免在解過擬合時一次改動模型、loss 與 scheduler，導致無法判斷真正的貢獻。

### 6.2 為什麼這些改動對應目前資料

目前 V2 CityFlow collector 傳入的是 DQN 已執行的 greedy action，因此現有資料全部是 `kind=action`，不是完整 Q distribution。對這批資料，`temperature=2` 與 Q-scale 實際不參與 action-only loss，主要監督就是 one-hot CE。V4 只在 training batch 對 action-only rows 使用合法 action smoothing：

\[
\tilde y=(1-\epsilon)y+\epsilon U(\mathcal A_{legal}),\qquad \epsilon=0.05,
\]

validation 仍使用原始未平滑 label，因此不會藉由改鬆驗證 target 來製造較好分數。這項改動針對「agreement 幾乎不變，但錯誤預測愈來愈過度自信」的現象。

V2 的 replacement sampler 在三個場景都各有 240 張、每 epoch 仍抽 720 次時，單一 epoch 預期只會看到約 63.2% 的 unique snapshots，其餘是重複抽樣。V4 先在每個 scenario 內 shuffle，再輪流交錯場景，確保每張 snapshot 每 epoch 剛好出現一次。若場景資料量不同，V4 保留原始樣本數，不偷偷複製小場景；跨場景平衡程度仍應從 metrics 檢查。

另外，V2 的 eager dataset 會把所有完整 graph objects 常駐記憶體；三圖 run 的 train/validation JSONL 已約 923 MB，13-network 加入大圖後風險更高。V4 初始化時仍逐行做完整 schema validation 與 SHA-256 記錄，但只保留 byte offset 與 `network/flow/episode/step`，取 batch 時再 seek 並解析該行。這降低 peak RAM、不改變資料內容，也讓 V2/V4 A/B test 能核對完全相同的 input hash；合併 JSONL 本身的磁碟占用仍存在，未來資料再擴大時仍應改成 sharded files。

### 6.3 EMA、adaptive LR 與 robust selection

每次 optimizer update 後維護：

\[
\bar\theta_t=d\bar\theta_{t-1}+(1-d)\theta_t,\qquad d=0.995.
\]

每個 epoch 同時記錄 raw 與 EMA validation；`best.pt`、`last.pt` 供 policy 載入的 `model_state_dict` 都是 EMA，checkpoint 內另存 `raw_model_state_dict` 與完整 `ema_state_dict` 供稽核。EMA 用來降低單一 noisy update 對部署權重的影響，不代表一定改善閉環 traffic metric。

不同 network 的合法 phase 數與 label noise 不同，raw NLL/KL 尺度不能直接拿來判定誰「最差」。V4 先以同一 run 尚未訓練的初始模型建立每個 scenario 的 baseline，令：

\[
r_s=\frac{L_s}{\max(L_{s,initial},10^{-6})},
\qquad S=\operatorname{mean}_s(r_s)+0.25\max_s(r_s).
\]

raw macro/worst KL 仍完整記錄供歷史比較，只有 scheduler、early stop 與 top-k 排名使用 dimensionless ratio。這能降低 phase 數尺度差異，但不能消除 noisy teacher 或 irreducible task conflict。

optimizer 預設為 AdamW（LR `2e-4`、weight decay `1e-3`），bias 與一維 normalization/scale 參數不做 decay。`ReduceLROnPlateau` 與 checkpoint 排名都依 `S`；scheduler 的 `patience=3`、factor `0.5`、最低 LR `1e-5`。early stopping 的前 15 epochs 只建立最佳基準、不消耗 patience；從第 15 epoch 起若累積 12 個 epochs 都沒有至少 0.2% 的相對改善便停止。normalized worst guard 可減少容易的 network 掩蓋 HZ4x4 類弱場景，但權重 0.25 仍是需要多 seed 消融的超參數，不是理論最佳值。

### 6.4 Checkpoint 與閉環選模

| 檔案 | 內容與用途 |
|---|---|
| `best.pt` | initial-loss-normalized robust offline score 最低的 EMA deployment weights |
| `last.pt` | 最近完整 epoch 的 EMA weights，並內含 raw model、optimizer、scheduler 狀態 |
| `candidate_epoch_XXXX.pt` | robust score 最好的 top-3 不同 epoch，供獨立 CityFlow validation rerank |
| `metrics.json` | 每 epoch raw/EMA、macro/worst scenario、LR、early-stop 狀態 |

checkpoint 先寫到同目錄 temporary file 再 `os.replace`，避免程序中斷留下半個 `best.pt`。`best.pt` 仍只是 offline best；正確的測試流程是用未參與資料收集的 validation flow/seed 跑 top-k，先比較 network-macro completion，再在完成率接近時比較 travel time，最後只對選定的一個 checkpoint 跑 final test。

目前 checkpoint 內雖保存 raw weights、EMA、optimizer 與 scheduler state，V4 **尚未提供或驗證 `--resume`**；`model_state_dict` 是 EMA、optimizer moments 則對應 raw weights，不能直接把兩者配在一起續訓。這些欄位目前用於部署、稽核與未來實作正確 resume，不應宣稱已支援斷點續訓。

### 6.5 執行方式與目前 all-network 任務

V4 可以直接重用 V2 的同步 graph 檔，不必再跑一次 CityFlow teacher collection：

```bash
python -m traffic_distill_comm_stable.train \
  --train /path/to/v2_run/train.jsonl \
  --val /path/to/v2_run/val.jsonl \
  --split-by episode --epochs 100 \
  --output /path/to/stable_student
```

也保留完整收集入口：

```bash
python -m traffic_distill_comm_stable.cityflow_train \
  --manifest traffic_distill/dqn_lane_max_all_cityflow_manifest.json \
  --epochs 100 --output /path/to/stable_cityflow_run
```

目前正在執行的 `scripts/train_all_cityflow_lane_max_then_distill.sh` 最後仍呼叫 V2 trainer；本次沒有中斷或熱修改該長任務。等它產生 `train.jsonl`、`val.jsonl` 後，應直接用上面的 V4 `train` 指令重用相同檔案與 seed，才能做公平比較，也避免對 13 張圖重複收集。

### 6.6 已完成驗證與尚未解決的部分

V4 新增的 sampler、label smoothing、EMA swap、normalized robust score、early stop、checkpoint provenance，以及三個 epoch 的完整 train/checkpoint/top-k eviction smoke test，共 7 項測試均已通過。這只證明程式管線可執行；**尚未有真實 CityFlow 訓練與閉環結果，不能先宣稱 V4 優於 V2。**

V4 仍未處理三個更大的泛化來源：

1. collector 尚未保存經 train-only scale 校準的完整 DQN Q distribution；
2. 資料仍是 teacher-controlled trajectory，尚未以 DAgger 收集 student 犯錯後真正會遇到的狀態；
3. 目前 movement geometry 沒有 turn angle、relative bearing 或 lane-group 關係，結構相似但方向語意不同的 teacher label 可能互相衝突。

因此 V4 是「先阻止已觀察到的訓練惡化並留下可閉環選模的候選」，不是跨-network 問題的最終解法。

---

## 7. V5：蒸餾初始化的 online RL `traffic_distill_comm_hybrid`

### 7.1 版本來源與適用範圍

V5 **從 V4 `traffic_distill_comm_stable` 衍生**。它先載入 V4 checkpoint 中經 validation 選出的 EMA `model_state_dict` 作為 actor 初始化，再建立全新的 student-controlled CityFlow rollout；之後的主要更新來自交通 reward，而不是繼續把 teacher-controlled JSONL 當成唯一訓練分布。

V5 使用獨立 package 與 online trainer，不修改 V4 offline trainer。靜態 JSONL 沒有 on-policy action probability、reward、next state 與正確 terminal/truncation boundary，不能直接冒充 PPO rollout；它只適合 V4 pretraining、teacher supervision 或明確標記的 DAgger auxiliary data。

正式多圖 rollout 不會同時常駐所有 CityFlow World 與每個路口的 DQN：同一 policy version 依序收集各 network × training seed、釋放 teacher/world，再一起做 PPO update。`--train-seeds` 可明確列出多個 simulator seeds。建立 DQN teacher 時會先保存並還原 Python、NumPy、Torch CPU/CUDA RNG，避免 teacher 數量或 network 排序改變 student categorical sampling stream。完整 graph observation先寫入每個 update 的暫存 JSONL shard，minibatch 才依 byte offset 讀回；小型 action/log-prob/value/reward sidecar 留在記憶體。成功更新後預設刪除暫存 shard，只有明確開啟 `--keep-rollout-snapshots` 才保留，避免 Xuancheng／Manhattan graph 的 Python object 同時耗盡 RAM。

這個版本要回答的是：「已有跨圖 imitation initialization 後，能否在不忘掉老師基本行為的前提下，用閉環 reward 修正累積誤差？」它和 V1–V4 的界線如下：

- V1–V4 是 offline supervised imitation；dataset 中的 state 主要由 teacher policy 走出來。
- V5 是 online actor-critic fine-tuning；state 由當下 student actor 真正控制 CityFlow 後產生。
- V5 可在這些 **student-visited states** 查詢凍結 teacher，作 same-state CE regularization 或存成 DAgger buffer，但 teacher action 絕不是 actor input。
- centralized critic、teacher checkpoint 與 optimizer 都只存在於訓練；部署只保留 communication actor。

V5 不是把 V4 改名，也不是保證能超越 DQN。若 V4 初始化、reward、critic 或 PPO update 任一處不正確，online fine-tuning 仍可能 policy collapse、遺忘或利用 metric 漏洞。

### 7.2 Actor 與 centralized graph critic

actor 沿用 V4/V2 的 variable-size local Transformer、雙向 phase-pair attention 與 legal phase mask。對同步 graph observation $G_t$ 中每個受控路口 $i$，共享 actor 輸出：

\[
\pi_\theta(a_{t,i}\mid G_t),
\qquad
\pi_\theta(\mathbf a_t\mid G_t)
=\prod_{i\in\mathcal I_t}\pi_\theta(a_{t,i}\mid G_t).
\]

factorization 表示一次 joint action 仍由每個路口的合法 local phase 組成；參數在所有路口共享，不建立固定長度的全網 action head。actor 可透過既有 phase communication 讀取相鄰狀態，但輸出仍遵守每個路口自己的 mask。這個乘積只描述 policy factorization；實作不計算容易隨路口數 underflow／爆炸的 joint probability ratio，而是逐 junction 算 ratio、先在 graph 內平均，再平均 graphs。

critic 是獨立參數的 centralized、permutation-invariant graph value head。它讀取 actor 已計算的 local phase latents：先只對合法 phases 做 node mean，再依 `graph_index` 對所有 nodes 做 graph mean/max pooling，最後由 MLP 估計單一 network state value：

\[
V_\phi(G_t)\approx
\mathbb E\!\left[\sum_{k\ge 0}\gamma^k r_{t+k}\mid G_t\right].
\]

目前 prototype 預設對送入 critic 的 actor latent 做 `detach`：value loss 只更新 critic head，不會因 raw return 很大而直接破壞 V4 actor encoder；actor 只接受 PPO、entropy 與 teacher CE 梯度。這是保護 warm start 的穩定選擇，不代表共享 backbone 永遠較差，未來若開放 critic-to-actor backprop 必須獨立消融並重新調 loss scale。critic 不得把 teacher action、未來 state、episode 完成結果或 final-test metadata 當作當下輸入。部署不執行 critic，因此不能用「critic 看得到全圖」掩飾 actor 推論時拿不到的訊號。

### 7.3 PPO/MAPPO objective

對 rollout buffer 中的舊 actor $\pi_{\theta_{old}}$，每個有效路口的 probability ratio 是：

\[
\rho_{t,i}(\theta)=
\frac{\pi_\theta(a_{t,i}\mid G_t)}
     {\pi_{\theta_{old}}(a_{t,i}\mid G_t)}.
\]

使用 centralized value 的 GAE：

\[
\delta_t=r_t+\gamma(1-d_t)V_\phi(G_{t+1})-V_\phi(G_t),
\qquad
\hat A_t=\delta_t+
\gamma\lambda\,[1-(d_t\lor q_t)]\hat A_{t+1},
\]

其中 $d_t$ 表示真正 terminal，$q_t$ 表示 time-limit／rollout truncation。truncation 保留 final-observation value bootstrap，但切斷 advantage recursion，不能串到 reset 後的新 episode；若同一 buffer 在 truncation 後接續 reset episode，必須另外保存每筆 transition 的 `next_values`，不能拿 reset state 的 $V_{t+1}$ 代替 final observation。現有 trainer 使用完整 finite-horizon true terminal，不會在一個 rollout 中拼接 episode；GAE API 對未提供 `next_values` 的中途 truncation 會 fail-fast。MAPPO-style clipped actor loss對合法、存在的 junction mask 做平均：

\[
\mathcal L_{clip}=
-\mathbb E_{t,i}\!\left[
\min\left(
\rho_{t,i}\hat A_t,
\operatorname{clip}(\rho_{t,i},1-\epsilon,1+\epsilon)\hat A_t
\right)\right].
\]

critic 使用 bootstrapped return $\hat R_t$ 的 value loss，actor 保留合法 phase entropy 防止過早塌縮：

\[
\mathcal L_V=\frac12\mathbb E_t[(V_\phi(G_t)-\hat R_t)^2],
\qquad
\mathcal H=\mathbb E_{t,i}[H(\pi_\theta(\cdot\mid G_t))].
\]

完整更新目標為：

\[
\mathcal L_{V5}=
\mathcal L_{clip}
+c_V\mathcal L_V
-c_H\mathcal H
+\lambda_T(u)\mathcal L_{teacher}.
\]

這裡真正控制「聽老師」與「看交通結果」取捨的是 $\lambda_T$、reward 定義與 PPO advantage，不是 optimizer learning rate。learning rate 只控制每次參數更新幅度；拿它直接代表交通好壞會把 objective 與數值穩定性混在一起。prototype 因此分開使用較小的 actor LR（預設 `3e-5`）與較大的新 critic LR（預設 `3e-4`），並讓 bias／normalization vector 不做 weight decay；actor 與 critic 也分別做 gradient clipping（預設 `0.5` 與 `1.0`），避免大尺度 critic 梯度壓縮 actor 更新。這些仍是待消融的起始值。

actor 的 PPO probability-ratio clip 預設 $\epsilon=0.2$；它不能直接拿來裁 raw traffic value，因為 critic return 可能是數十至數千的交通 cost 單位。`--value-clip-epsilon` 因此是獨立參數且預設關閉；若要開啟，必須根據固定 reward scale 設定而不能照抄 `0.2`。每次 update 會記錄 `value_clip_fraction`、return/value mean、explained variance，以及 actor/critic pre-clip gradient norm，讓 finite loss 不會掩蓋 critic 完全被裁掉或沒有追上 target。

PPO clip、advantage normalization、gradient clipping，以及未來若另加的 target-KL early stop，都只能限制單次更新幅度，不能保證 reward 真的改善。每次 rollout 的 old-policy log probability、legal mask、terminal/truncation flag 與 critic value 必須一起保存，否則 ratio 或 GAE 會失真。V5 會拒絕在同一次 PPO update 混用不同 `policy_version`。

### 7.4 Same-state teacher CE、DAgger 與權重退火

在 student action 執行前先凍結當下 $G_t$，對每個 junction 查詢對應的 frozen teacher 最終合法 action $a^T_{t,i}$。teacher regularizer 是：

\[
\mathcal L_{teacher}=
-\mathbb E_{t,i}\left[
\log\pi_\theta(a^T_{t,i}\mid G_t)
\right].
\]

若未來 teacher collector 提供 train-only scale 校準的 Q distribution，可把 CE 換成合法 phase 上的 KL；不同 reward teacher 的 raw Q 仍不可直接混合。若 teacher 有 guard，必須標註 guard 後真正執行的 action，而不是 guard 前 raw-Q argmax。

這裡的資料是由 student policy 訪問、teacher 在 **同一 state** 補標，因此具有 DAgger-style 意義。實作可以直接把 CE 加進當次 PPO minibatch，也可以把完整 synchronized graph 與 label 寫入明確標記 iteration/source 的 aggregation buffer；兩者都不能把 validation 或 final-test rollout 加回 training。

teacher 權重隨 optimizer update $u$ 由高到低退火：

\[
\lambda_T(u)=
\lambda_{T,end}+
(\lambda_{T,0}-\lambda_{T,end})
\max\!\left(0,1-\frac{u}{U_T}\right).
\]

前期較大的 $\lambda_T$ 用於限制 V4 actor 突然遺忘；後期較小的權重讓 reward 有機會修正 teacher 的次最佳行為。$\lambda_T=0$、固定不退火與不同 $U_T$ 都必須做消融；若始終依賴很大的 teacher loss 才不崩潰，代表 online RL 本身尚未建立可信改善，而不是 V5 已成功。

### 7.5 Completion-aware censored TTS reward 與防 gaming

只最小化「已完成車輛的平均 travel time」會產生明顯漏洞：controller 可以讓難走的車留在網路、等待插入或永遠不完成，使已完成樣本看起來更快。V5 因此使用 scheduled-demand backlog 作主要 dense cost。令當下應出發需求、真正完成數與未完成 backlog 分別為：

\[
B_t=E_t-C_t,
\]

其中 $E_t$ 包含已到預定出發時間但仍在等待插入 CityFlow 的車，$C_t$ 只能計算真正離開 simulator 的車。以決策間隔 $\Delta t$、queue $Q_t$、spillback measure $S_t$、starvation measure $R_t$ 與 rollout 前固定的 scenario normalizers $Z_E,Z_Q,Z_S,Z_R$，每一步 cost 是：

\[
c_t=\Delta t\left(
w_B\frac{B_t}{Z_E}
+w_Q\frac{Q_t}{Z_Q}
+w_S\frac{S_t}{Z_S}
+w_R\frac{R_t}{Z_R}
\right)
+\mathbf 1_{terminal}\,w_T\frac{B_t}{Z_E},
\qquad r_t=-c_t.
\]

核心項 $\sum_t\Delta t B_t$ 是 finite-horizon censored total time spent 的離散積分：對 horizon $H$ 前完成的車近似累積 $c_v-s_v$，對未完成車至少累積 $H-s_v$。$w_TB_H/Z_E$ 再對 terminal backlog 加 completion-aware penalty；queue、spillback 與 starvation 是可設定 shaping，不能取代 backlog 主項。目前 online trainer 的預設權重為 $w_B=1.0,w_Q=0.1,w_S=0.5,w_R=0,w_T=10.0$，但這些數值仍需 train/validation 消融，不能視為已證明最佳。`starvation` 欄位與 loss 已預留，現有 trainer 因尚無經稽核的 max-red tracker 而明確傳入 0，並拒絕非零 `--starvation-weight`；未來加入實際 tracker 前，不能把它宣稱為 starvation 保護。

reward 實作必須遵守以下防 gaming 條件：

- $E_t$ 由固定 flow schedule 與當前時間決定，且單調不減；等待插入、一般 lane 與 lane-link 中尚未完成的車都不能憑空消失。
- 不可因 active vehicle 暫時為零而提早結束 episode；horizon、需求、action interval 與 clearance policy 在 controller 間固定。
- 正式預設為 `360 decisions × 10 ticks = 3600 ticks`，並在建構每張圖時檢查最後 scheduled departure 是否已包含；若 flow 在 3599 之後仍有 demand，必須增加 `--rollout-decisions`。短管線測試只有明確指定 `--allow-partial-demand-horizon` 才可執行，且不得拿來和完整 3600 秒測試混報。
- decision interval（秒）必須嚴格大於該 network 最長黃燈／clearance 時間；每個 interval 結束還會核對 sampled phase 已成為實際 active green，否則立即停止，避免 PPO 把未執行的 action 當成 behavior action。
- 未完成車不可從 travel-time 分母消失；completion、unfinished count 與 raw censored TTS 必須另外記錄。
- $Z_E,Z_Q,Z_S,Z_R$ 必須在 rollout 前由 scenario demand/capacity 固定，不能依 student 當次表現動態縮放；advantage normalization 也只能使用 training rollout。
- backlog、queue、spillback、starvation 與 terminal penalty 必須分項記錄；額外 phase-switch shaping 若加入也必須有界且另列。
- $w_T$ 過大可能讓策略只追 throughput、過小則可能容忍尾端塞車，因此必須在 validation 預先固定並消融，不能看 final test 選值。

即使 reward 定義正確，較高 return 也不自動等於所有交通指標都改善；仍需同時報告 completion、completed/eligible travel time、censored TTS、mean/max queue、spillback 與各 network 的分布。

### 7.6 Checkpoint、續訓與部署邊界

V5 checkpoint 至少包含：

- actor 與 centralized critic 的 `state_dict`；
- actor/critic optimizer state，以及若有使用時的 scheduler/AMP scaler state；
- PPO old-policy／rollout update counters 與 reward-normalization state；
- Python、NumPy、Torch CPU/CUDA 與 rollout sampler RNG state；
- V4 initialization checkpoint hash、teacher checkpoint hashes、flow/config hashes；
- training 指標、global decision/update counters 與版本化 config；若加入 validator，才可另存獨立 validation 指標。

目前 prototype 的 `last.pt` 保存 **PPO 更新後** actor、critic、optimizer、RNG、來源 hash 與完整 history，供稽核及後續實作正確 resume；CLI **尚未提供或驗證 `--resume`**，所以現階段不能聲稱可無縫續訓。rollout return 屬於產生它的更新前 behavior policy，因此 `best_training_return.pt` 會在 optimizer step 前保存那個完全相同的 policy，並記錄 `scored_policy_version`，不會把 $\theta_{u-1}$ 的分數錯冠到 $\theta_u$。它仍只是一個 training diagnostic，不能當作泛化最佳；`last.pt` 則可能尚未產生過新 rollout。目前也尚未自動產生 validation `best.pt`，正式最佳模型必須另用獨立 closed-loop validation 選出。只保存 actor 而遺失 critic/optimizer/RNG 不能稱為可重現 resume。部署匯出則相反：只需要 actor weights、actor config、feature schema 與必要 provenance，不能依賴 critic、teacher、reward calculator或訓練 buffer 才能選 action。

### 7.7 Train／validation／final test 隔離

V5 比 offline distillation 更容易發生互動式資料洩漏，因此切分必須先於 rollout 固定：

| 集合 | V5 允許的用途 | 明確禁止 |
|---|---|---|
| Train network/flow/seed | PPO/MAPPO update、critic fit、teacher same-state CE、DAgger buffer、reward normalization | 讀取 final-test episode 統計 |
| Validation network/flow/seed | deterministic/stochastic closed-loop 評估、early stop、`best.pt` 選擇、$w_T$/超參數選擇 | gradient、optimizer step、teacher 補標後回灌、更新 normalization |
| Final test network/flow/seed | 對完全凍結的單一 checkpoint 報告最終 metrics | checkpoint rerank、再訓練、DAgger、重新調 reward |

V4 actor initialization 自己也必須遵守相同邊界：若 V4 pretraining 已看過所謂 held-out network/flow，V5 便不能再宣稱對它是 zero-shot。真正的 cross-network 實驗需從 V4 JSONL、V5 online rollout、teacher calibration 到 checkpoint selection，整條 pipeline 都排除 test network。

目前 trainer 支援一組 train manifest、選定 networks 與多個 `--train-seeds`，但**尚未自動執行 validation manifest、做 split hash 去重或產生 validation-selected `best.pt`**。因此現有 `best_training_return.pt` 不可改名冒充 validation best；正式 cross-flow／cross-network 實驗開始前，仍須把 train/validation/final manifests 與 V4 pretraining provenance 另外稽核並固定。

### 7.8 目前證據與必要消融

V5 已完成單圖／雙圖、單 update／雙 update 的真實 CityFlow 短 horizon 管線 smoke，包含 teacher-free legal-action evaluation、teacher 權重退火、依序釋放 world/teacher 與磁碟 rollout shard 清理；這只證明 plumbing 能跑。V5 目前**尚未有正式完整 horizon、多 seed 的穩定性或閉環改善證據**。不能因為使用 PPO/MAPPO、centralized critic、DAgger 或 completion-aware reward 就宣稱收斂更穩、完成率更高、超越 teacher 或能跨 network。

最小消融應固定 flow、horizon、environment steps、PPO updates、V4 initialization hash 與至少三個 training seeds：

1. 凍結 V4 EMA actor，不做 online update；
2. V4 initialization + PPO/MAPPO，$\lambda_T=0$；
3. 加固定 teacher CE；
4. 固定 teacher CE 改為 annealed teacher CE；
5. online CE 與寫入 aggregation buffer 後重訓的 DAgger 對照；
6. centralized graph critic 與 local／簡化 pooled critic 對照；
7. V4 EMA initialization 與 random initialization 對照；
8. censored TTS 無 terminal penalty、completion-aware terminal penalty 與不同 train-only $w_T$ 對照；
9. actor/critic learning rate、PPO clip、entropy 與 teacher anneal 的小型預註冊 sweep。

主要判讀順序應是：policy update 是否有限且可重現、validation censored TTS／completion 是否改善、各 network 最差退化是否可接受，最後才看 completed-only travel time。任何只在單一 seed、單一 network 或 final test 反覆挑出的提升都不足以支持 V5 有效。

---

## 8. 五版的資料流與部署差異

| 項目 | V1 | V2 / V3 / V4 | V5 |
|---|---|---|---|
| 訓練資料單位 | 一個 intersection | 一次完整 network snapshot | online graph transition／rollout chunk |
| batch-size 的意義 | junction samples | graph snapshots | PPO minibatch 中的 time × graph samples |
| policy action 呼叫 | `StudentPolicy.act(intersection_ids, step)` | `CommunicationPolicy.act(step)`，回傳所有 junction actions | actor 同 communication policy；training 額外保存 log-prob/value |
| 鄰居 input | 無 | physical lane phase-pair edges | actor 同 V4；critic 對完整 graph 的 node latents 做 mean/max pooling |
| 對孤立路口 | 一般本地推論 | null message，應退化為本地決策 | actor 同 V4；critic pooling 仍須正確 mask |
| teacher 用途 | offline label | offline same-state label | 僅 train rollout 的 CE/DAgger regularizer，可退火至零 |
| critic 用途 | 無 | 無 | centralized training only，部署移除 |
| replay／CityFlow 評估 | 已實作並用於 V1 | V2 已有三圖閉環；V3 尚未整合；V4 evaluator/smoke 已實作但尚無正式結果 | teacher-free evaluator 可產生 replay，並檢查 training horizon/action interval、報告同 reward 分項、censored TTS、completion、queue、spillback；online trainer 不存 training replay，正式 validation/test 尚無結果 |
| checkpoint 相容性 | 僅 V1 | V4 模型權重與 V2 架構相同；V3 因新增參數而不相容 | actor 由 V4 EMA 初始化；完整 V5 checkpoint 另含 critic/optimizer/RNG，不能當 V4 checkpoint |

V2/V3/V4 的 graph collector 需在每次 decision：先凍結當前 World、一次讀取全網路觀測、對每個 node 查詢同一時刻的 teacher label，最後才執行 joint action。V5 也必須保持相同順序，但 joint action 來自 student actor；teacher 只對凍結的同一 state 補標，不能先執行 teacher action再把結果偽裝成 student-visited state。這是防止同步圖混入不同時間點、future information 或 teacher side effects 的必要條件。

---

## 9. 該優先往哪裡改進

下面按「最先做、對研究可信度影響最大」排序，而不是按新增模組的炫目程度排序。

### 優先級 A：擴充且正確切分資料

目前已完成的 V1/V2 正式 student 只有 hz4x4、cologne1、xuancheng 三個 network；all-network teacher 任務雖已啟動，但完成前仍不能視為可用資料。既有每個 scenario 的 train/validation 是不同 seed 與時間窗，但不是未見 network/flow。應收集：

- 每張圖的多個 OD/flow、尖離峰與不同 demand scale；
- 多個 simulator seed；
- 形狀與大小差異更大的 road networks；
- 壅塞、spillback、事故/需求突變等 stress conditions。

資料切分應至少分三層：

| 集合 | 用途 | 不能做的事 |
|---|---|---|
| Train | 更新權重 | 不可包含 final test 的 flow/network |
| Validation | early stopping、超參數、teacher scale/selection | 不可再用來聲稱泛化結果 |
| Final test | 完整未見 flow 或未見 network 的閉環 CityFlow | 不可拿它反覆調參或再蒸餾 |

最有說服力的設計是 leave-one-network-out：用多張圖訓練，保留一整張 network（含所有 flow）只做最終 test。

### 優先級 B：修正已觀察到的過擬合

V1 的最佳 KL 在 epoch 2、V2 在 epoch 42，兩者到 epoch 300 都明顯惡化；第一步不是加更深網路，而是：

1. 依 validation macro KL 做 early stopping，保存 best checkpoint；
2. 對 learning rate、weight decay、dropout、batch size 做小型 sweep；
3. 以 network × flow 平衡取樣，避免 Xuancheng 的路口數壓過小圖；
4. 減少 epoch 預算，或加 scheduler；
5. 每個設定至少跑 3 seeds，報告平均與變異，而非單一幸運 seed。

V2 的 graph batch 更大、更慢，因此要先量測「每一個 optimizer update」的 validation 曲線，不應複製 V1 的 300 epochs 就假設合理。比較時優先對齊 optimizer updates、資料抽樣與 wall-clock，而非只對齊 epoch 數。

V4 已把上述 early stop、無放回 interleave、plateau scheduler 與 EMA 實作成可跑的候選，但仍必須用相同真實 JSONL、多 seed 與閉環結果證明，而不能把機制名稱當成改善證據。

### 優先級 C：處理 closed-loop distribution shift

離線 demonstration 中的 state 由 DQN teacher 走出來；部署後 student 只要在某些 phase 判錯，就會走到 teacher dataset 未覆蓋的新狀態。這是 V1 在 imitation metric 尚可、閉環 travel time 仍比 teacher 差的合理假說之一。

建議採 DAgger-style 資料聚合：

1. 使用現有 student 在 CityFlow rollout；
2. 在 student 真正遇到的 states 查詢凍結 DQN teacher；
3. 將新資料加入訓練集，但保留 source/iteration metadata；
4. validation/final test 不可混入這些資料；
5. 再測試 traffic metrics 是否縮小與 DQN 的 gap。

對 V2/V3/V4，資料仍必須以完整 synchronized graph snapshot 收集，不能降回獨立 junction samples。V5 已把「student rollout 上查詢 same-state teacher」納入可訓練流程，但在真實多 seed 結果完成前，這只能視為 DAgger/regularization 的候選實作，不能視為 distribution shift 已解決。

### 優先級 D：讓溝通更符合交通傳播時間

現在 V2/V3/V4 與 V5 actor 都用同一 decision instant 的直接鄰居資訊，這不等於車已經從上游瞬間抵達下游。要研究綠波或協調，較值得加入：

- 依 road length / speed 對齊的歷史訊息延遲；
- edge-specific travel-time buckets 或 learned temporal edge encoder；
- 只在 physically reachable 的時間範圍使用上游訊息；
- 通訊延遲／遺失時的 ablation。

這些需要新增資料對齊規則與 regression tests；不能只把 communication rounds 加大後就稱為 time-aware coordination。

### 優先級 E：安全與動作可行性

student 目前依賴 CityFlow `World` 處理黃燈/clearance，並可接受外部 legal phase mask；它本身不保證 min-green、pedestrian、spillback 或安全關鍵約束。若要部署或做更可信比較，應：

- 把明確安全限制保留為 action shield/constraint layer；
- 將 guard 的「最終執行动作」當 teacher label，而非 raw-Q argmax；
- 同時報告 max queue、未完成車數、spillback 次數/時間，而非只看完成車 travel time；
- 為 empty/all-red candidate phases 建立明確的 roadnet audit。

### 優先級 F：讓 V3 只保留有證據的機制

V3 應以 V2 為 control 做真實資料 ablation。若 heuristic 在 validation 與 closed-loop 都沒有改善，就不要因為它「看起來像 max-pressure」而保留；若 zero-init gate 導致 learning 太慢，可嘗試小的非零初始值或較長 warmup，但要和 control 同 budget 對比。每個新增機制都需要回答：

1. teacher KL 是否改善？
2. 未見 flow/network 是否改善？
3. CityFlow travel time、completion、queue、spillback 是否改善？
4. 代價增加多少記憶體、wall-clock 與資料量？

### 優先級 G：稽核 V5 的 reward 與 online update

V5 增加的風險不是只有過擬合，還包括 reward gaming、critic leakage 與 PPO update 不可重現。正式長訓練前應先驗證：

1. censored TTS 與逐步 unfinished-vehicle 積分在小型 deterministic flow 上數值相等；
2. 未插入、仍在 lane-link、仍在一般 lane 的車都不會被誤算成完成；
3. terminal 與 rollout truncation 在 GAE 中分開；
4. 同一 checkpoint + RNG state resume 後能重現下一段 rollout/update；
5. validation/test 不載入 teacher、不更新 reward normalization，也不寫入 DAgger buffer；
6. actor 匯出後不建立 critic 或 DQN 仍能獨立產生合法 action。

---

## 10. 建議的實驗矩陣

| Stage | 對照組 | 主要判讀 | 通過條件 |
|---|---|---|---|
| A. Local baseline | V1、固定 epoch budget | validation KL、action agreement | 不發生明顯 train/val divergence |
| B. Communication value | V2 `--no-communication` vs V2 full | 同一 graph data 的 KL 與 closed-loop metrics | full 在多 seed 不劣於 local control |
| C. Stable recipe | V2 vs V4，共用完全相同 JSONL/seed/updates | raw/EMA KL、worst scenario、top-k 閉環 | 多 seed 下過擬合縮小且閉環不劣於 V2 |
| D. Enhanced ablation | V2、V3 各單一開關、V3 full | 哪一項真正貢獻改善 | 只保留有一致收益者 |
| E. Cross-flow | train flow vs held-out flow | 完成率、travel time、queue | 未見 flow 的退化可接受且優於規則式 baseline |
| F. Cross-network | leave-one-network-out | zero-shot CityFlow metrics | 不以 test network 作 teacher selection/finetune |
| G. DAgger | offline-only vs data aggregation | teacher/student gap 是否縮小 | 不污染 validation/final test |
| H. Hybrid online RL | frozen V4 vs V5 without/with annealed teacher CE | censored TTS、completion、worst-network gap | 多 seed 改善且不靠 final test 選模 |
| I. V5 critic/reward | centralized vs簡化 critic；無/有 terminal completion penalty | explained variance、return、reward component、traffic metrics | reward 改善與真實 completion/TTS 同方向，沒有 gaming |

所有比較固定：CityFlow flow、simulator seed、horizon、action interval、yellow/clearance policy，以及 replay 設定。offline 比較對齊 JSONL 與 optimizer updates；V5 比較對齊 environment steps、rollout length 與 PPO update 次數。每個 closed-loop run 保留 metrics、roadnet log、replay 與 checkpoint hash。

---

## 11. 目前應如何選擇版本

| 目的 | 建議版本 | 原因 |
|---|---|---|
| 先建立可比較 baseline、快速迭代輸入與 loss | V1 | 最省資料與算力，已有真實閉環基準 |
| 驗證「鄰居 phase/state 是否真的有額外價值」 | V2 | 是最直接、最少額外假設的 communication model |
| 研究壓力先驗、回堵偏好與訓練穩定化 | V3 | 必須搭配 V2 control 與 ablation，不可預設全開最好 |
| 針對已觀察到的後期過擬合，保留可閉環重排的候選 | V4 | 與 V2 同架構，能隔離 sampler／EMA／選模／early-stop 的效果 |
| 研究 student-controlled state、DAgger 與直接最佳化 traffic reward | V5 | 從 V4 EMA warm-start，以 PPO/MAPPO fine-tune；部署不需 teacher/critic |
| 追求比 DQN 更低 travel time | V5 是研究候選，但仍須 V4/teacher/rule-based controls | online RL 有最佳化空間，也有 collapse、reward gaming 與過度調參風險；尚無實證 |

目前最合理的研究順序是：等 all-network teacher 與 V2 graph data 完成後，以相同 JSONL 跑 V4；對 V2/V4 做多 seed offline 與 top-k 閉環比較；凍結一個通過 validation 的 V4 EMA checkpoint作為 V5 初始化，再依第 7.8 節逐項加入 PPO/MAPPO、teacher CE、critic 與 completion penalty。V3 機制、校準 Q teacher、多 flow/network holdout 仍需獨立消融；不能把 V5 在 seen flows 的 online fine-tuning 當成跨-network 泛化。

---

## 12. 相關程式與既有設計文件

- V1 實作：[`traffic_distill/`](../traffic_distill/)
- V2 實作：[`traffic_distill_comm/`](../traffic_distill_comm/)
- V3 實作：[`traffic_distill_comm_plus/`](../traffic_distill_comm_plus/)
- V4 實作與操作說明：[`traffic_distill_comm_stable/`](../traffic_distill_comm_stable/)
- V5 hybrid actor-critic 實作：[`traffic_distill_comm_hybrid/`](../traffic_distill_comm_hybrid/)
- V1 完整設計：[`unicorn_transformer_distillation.md`](unicorn_transformer_distillation.md)
- V2 完整設計：[`unicorn_transformer_distillation_communication.md`](unicorn_transformer_distillation_communication.md)
- V3 完整設計：[`unicorn_transformer_distillation_enhanced.md`](unicorn_transformer_distillation_enhanced.md)
- V2 最新 300-epoch 指標：[`metrics.json`](../data/output_data/tsc/distill_dqn_comm_cityflow_latest_teachers_300ep_20261007_run1/student/metrics.json)
- V2 最新 CityFlow 閉環：[Cologne](../data/output_data/tsc/distill_dqn_comm_cityflow_latest_teachers_300ep_20261007_run1/eval_cologne1_best_seed2/metrics.json)、[HZ4x4](../data/output_data/tsc/distill_dqn_comm_cityflow_latest_teachers_300ep_20261007_run1/eval_hz4x4_best_seed2/metrics.json)、[Xuancheng](../data/output_data/tsc/distill_dqn_comm_cityflow_latest_teachers_300ep_20261007_run1/eval_xuancheng_best_seed2/metrics.json)
- V1 300-epoch 指標：[`metrics.json`](../data/output_data/tsc/distill_dqn_original_cityflow_300ep_20261005_run1/student/metrics.json)
- V1 CityFlow 比較：[student](../data/output_data/tsc/distill_dqn_original_cityflow_300ep_20261005_run1/eval_hz4x4_seed2_replay_run4/metrics.json)、[DQN](../data/output_data/tsc/distill_dqn_original_cityflow_300ep_20261005_run1/compare_hz4x4_seed2_dqn_run2/metrics.json)、[MaxPressure](../data/output_data/tsc/distill_dqn_original_cityflow_300ep_20261005_run1/compare_hz4x4_seed2_maxpressure/metrics.json)、[FixedTime](../data/output_data/tsc/distill_dqn_original_cityflow_300ep_20261005_run1/compare_hz4x4_seed2_fixedtime/metrics.json)
