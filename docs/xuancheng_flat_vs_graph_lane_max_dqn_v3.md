# Xuancheng Flat Lane-Max DQN 與 Graph Lane-Max DQN v3 實作比較

**適用範圍**　LibSignal 的 Xuancheng CityFlow 實驗。Flat 指 `dqn_lane_max_reward`，Graph v3 指 `dqn_graph_lane_max_reward_equivariant_v3`。第 1–7 節記錄現有程式，第 8 節提供可獨立實作的消融修改範例。

兩個模型的即時輸入來源都是**進入車道車輛數和目前號誌相位**，輸出都是**每個合法相位的一個 Q 值**。Flat 用固定順序的向量直接算 Q 值。Graph v3 多利用車道容量、車道的連接關係，以及每個相位允許哪些移動，並以不同方式組合這些資料。

## 1. 先看資料會長什麼樣子

| 項目 | Flat Lane-Max DQN | Graph Lane-Max DQN v3 |
|---|---|---|
| 進入車道 | 每條車道的原始 `lane_count` | 每條圖上進入車道的 `lane_count / 估算容量`，裁切到 `[0, 2]` |
| 出口車道 | 向量只收進入車道 | 有出口車道節點，其即時車輛數欄位固定為 0 |
| 目前相位 | 相位 one-hot 接在車輛數後 | 相位 one-hot 供評分使用，另轉成目前相位的邊旗標 |
| 路口結構 | 車道的位置由輸入欄位順序表示 | 用節點、正向邊、反向邊及自環明確表示 |
| 候選相位 | 最後一層第 `a` 個輸出對應相位 `a` | 用相位與移動遮罩，取出相位 `a` 服務和未服務的移動 |
| 神經網路輸出 | `[B, A]` | `[B, A]` |
| Agent 動作 | 測試及貪婪決策時選 `argmax(Q)` | 同樣選 `argmax(Q)` |

下面用一個簡化路口貫穿全文。假設有三條進入車道 I1、I2、I3，車輛數是 4、8、2，估算容量是 5、10、10。有兩條出口車道 O1、O2，以及三條正向移動。

| 移動 | 車道連接 | 相位 0 放行 | 相位 1 放行 |
|---|---|---:|---:|
| m1 | I1 → O1 | 1 | 0 |
| m2 | I2 → O1 | 1 | 0 |
| m3 | I3 → O2 | 0 | 1 |

若目前是相位 0，Flat 輸入是 `[4, 8, 2, 0, 1, 0]`。前三個是車輛數，第四個是 generator 為三車道路口補的 0，最後兩個是目前相位 `[1, 0]`。Graph 的五個節點則是 `I1:[0.8,1]`、`I2:[0.8,1]`、`I3:[0.2,1]`、`O1:[0,0]`、`O2:[0,0]`。Graph 還帶著這五個節點如何連接，以及上表兩個相位各自服務哪些移動。

## 2. Flat 的實作

| 步驟 | 程式位置 | 實際處理 |
|---|---|---|
| 建立觀測 | [DQNAgent.__init__](../agent/dqn.py#L24) | `LaneVehicleGenerator(world, intersection, ['lane_count'], in_only=True, average=None)` 按 generator 的車道順序讀取進入車道車輛數。 |
| 處理短向量 | [LaneVehicleGenerator.generate](../generator/lane_vehicle.py#L136) | 兩條或三條車道會補零到四欄。計算模型輸入維度應使用 `ob_generator.ob_length`。 |
| 取得相位 | [IntersectionPhaseGenerator.generate](../generator/intersection_phase.py) | CityFlow 回傳 `current_phase`，這是控制器的相位索引。 |
| 組合輸入 | [DQNAgent.get_action](../agent/dqn.py#L147) | 將 `[B, N_obs]` 與相位 one-hot `[B, A]` 沿欄位串接成 `[B, N_obs+A]`，轉成 float32。Replay 訓練時由 `_batchwise()` 做同樣的組合。 |
| 計算 Q 值 | [DQNNet](../agent/dqn.py#L316) | `Linear(N_obs+A,20) → ReLU → Linear(20,20) → ReLU → Linear(20,A)`。 |
| 選擇動作 | [DQNAgent.get_action](../agent/dqn.py#L147) | 測試時回傳最大 Q 值的索引。訓練時可能依 epsilon 隨機選相位。 |

`DQNLaneMaxRewardAgent` 繼承這套觀測、網路和動作流程，另外維護每條進入車道的飽和時間，並修改 `get_reward()`。同一條車道在 Flat 的觀測向量裡仍是原始車輛數。**計算 reward 用的容量和正規化，與送進 Q 網路的觀測是兩條流程。** [Lane-Max agent](../agent/dqn_lane_max_reward.py)

**實際影響**　MLP 可以學到任意固定欄位之間的組合，例如「I1、I2 同時車多時提高相位 0」。這個對應存在於訓練權重裡，每個位置有獨立的權重。若同一份 checkpoint 的車道欄位順序變了，權重會讀到不同車道。Flat 每次只需處理一條向量和三層全連接運算。

## 3. Graph v3 怎麼建立輸入

### 3.1 建立靜態路口圖

`_init_graph_topology()` 逐一讀取 `self.inter.lanelinks_of_roadlink`。CityFlow 的一個 `roadLink` 可以含多個 `laneLink`，程式會為每個 `laneLink` 建一條正向邊，也保留它屬於哪個 `roadLink`。凡是出現在連接起點或終點的車道都成為節點，並以車道 ID 排序建立索引。判斷進入車道用的是 `self.inter.startlanes`。若某條實體車道沒有出現在任何 `laneLink`，它就沒有對應圖節點。因此在核對同一路口的兩份觀測時，要比對 lane ID，不能只比輸入長度。 [圖建立方式](../agent/dqn_graph_lane_max_reward.py#L99) · [CityFlow 路網解析](../world/world_cityflow.py#L56)

對每條正向邊 `i → j` 增加反向邊 `j → i`，再為每個節點加自環 `i → i`。反向邊是圖上的資訊傳遞方向。例子有五個節點和三條正向邊，所以共 `3 + 3 + 5 = 11` 條有向邊。O1 有來自 I1、I2 的正向邊，加上 O1 自環。圖在路口初始化時建好，切換每小時 flow 時，車輛數會變，路網和相位對應仍沿用相同設定。

每個節點的車道估算容量用以下方式取得。有效長度是道路折線長度扣掉兩端非虛擬路口的寬度，再限制為非負數。除數是設定的車輛間距，Xuancheng 使用 7.5 公尺。

```text
容量 = max(1, floor(有效長度 / spillback_vehicle_spacing))
```

### 3.2 建立每次決策的資料

以下 `B` 是 batch 大小，單次決策時為 1，訓練更新時通常為 64。圖中有 `L` 個節點、`E` 條有向邊，其中 `M` 條是供相位評分使用的正向 lane link。該路口有 `A` 個合法相位。

| 傳給 v3 網路的資料 | 形狀 | 怎麼實作 |
|---|---|---|
| `nodes` | `[B, L, 2]` | 進入節點是 `[clip(lane_count/capacity,0,2), 1]`，出口節點是 `[0,0]`。 |
| `edges` | `[B, E, 1]` | 邊所屬的 road link 若由**目前相位**放行，值為 1。對應正向邊和反向邊共享此旗標，自環為 0。 |
| `phase` | `[B, A]` | 目前相位的 one-hot。評分時每個候選相位只拿自己的那一格，得到「這個候選是不是目前相位」的一個 0 或 1。 |
| `edge_index` | `[2, E]` | 第一列是邊起點索引，第二列是邊終點索引。 |
| `action_edge_mask` | `[A, E]` | 每列描述一個**候選相位**會放行哪些正向邊，從 `availableRoadLinks` 建立。反向邊與自環此處都是 0。 |
| `physical_edge_mask` | `[E]` | 標記實體正向 lane link。即使某條正向 lane link 沒有被任何控制相位服務，仍可進入「未服務」的彙整。 |

**目前相位和候選相位使用不同資料。** 在例子裡，目前相位是 0，所以 m1、m2 的邊旗標為 1，m3 為 0。網路還是會給候選相位 1 打分，評分時會查相位 1 的靜態遮罩 `[0,0,1]`，因此把 m3 放進「服務」那組。換言之，圖編碼的狀態只有一份，各候選相位用不同遮罩讀取它。 [節點觀測](../agent/dqn_graph_lane_max_reward_equivariant_v3.py#L166) · [目前相位的邊旗標](../agent/dqn_graph_lane_max_reward_matched.py#L108) · [候選相位遮罩](../agent/dqn_graph_lane_max_reward_phase_equivariant.py#L105) · [正向邊遮罩](../agent/dqn_graph_lane_max_reward_equivariant_v2.py#L123)

**容量正規化的影響**　I1 和 I2 雖然有不同車輛數，兩者的相對滿載程度都是 0.8。這有助於用一致的尺度比較長短不同的車道，但原始車輛數與獨立的容量欄位都沒有送入 v3。就節點的數值欄位而言，`4/5` 和 `8/10` 會變成同一個值，超過 2 的比例也會被裁成同一個值。出口的真實壅塞、特定轉向的即時需求、等待中車輛數與鄰路口的狀態均在這兩個模型的 Q 網路觀測範圍之外。

## 4. Graph v3 的兩層訊息傳遞

Xuancheng v3 設定隱藏寬度 `H=32`，跑兩輪。各輪使用自己的 edge update 和 node update 參數。以下的向量皆由模型學習，只有範例中的車道數據和遮罩是預先給定的。 [v3 網路定義](../agent/dqn_graph_lane_max_reward_equivariant_v3.py#L23) · [Xuancheng v3 設定](../configs/tsc/dqn_graph_lane_max_reward_equivariant_v3_xuancheng_0403h20.yml)

### 4.1 將原始特徵編成向量

- 每個車道通過共用的 `Linear(2,32) → ReLU`，得到 `h`，形狀是 `[B,L,32]`。
- 每條邊通過共用的 `Linear(1,32) → ReLU`，得到 `e`，形狀是 `[B,E,32]`。旗標 0 經過有 bias 的編碼器後也可能得到非零向量。

用共用的編碼器，代表所有車道的兩個輸入欄位都用同一套權重解讀，後面再靠連接關係區分它們。Flat 的第一層則為每個輸入位置學習不同權重。

### 4.2 先更新每條邊

以 I1 → O1 為例，將原邊向量、I1 向量、O1 向量串成 96 維，用 `Linear(96,32) → ReLU → Linear(32,32)` 產生更新量。加上舊向量後再過 ReLU。

```text
e_new[I1→O1] = ReLU(e_old[I1→O1] + EdgeMLP([e_old[I1→O1], h_old[I1], h_old[O1]]))
```

這一步讓一條邊帶有兩端車道的上下文。正向邊和反向邊的初始旗標相同，但兩端車道在串接時的順序不同，更新後可帶有不同訊息。加回舊向量是殘差連接，讓下一輪有一條直接取得舊表示的路徑。

### 4.3 再更新每個車道

對 O1，使用更新後的 I1 → O1、I2 → O1 和 O1 自環三條邊：

```text
m[O1] = (e_new[I1→O1] + e_new[I2→O1] + e_new[O1→O1]) / 3
h_new[O1] = ReLU(h_old[O1] + NodeMLP([h_old[O1], m[O1]]))
```

程式用 `index_add_` 依終點加總，再除以 `bincount` 得到的入邊數。`NodeMLP` 是 `64 → 32 → 32`，中間有 ReLU。平均可降低「只因邊數較多，總和就較大」的影響，也可能稀釋個別很強的訊號。下一輪更新邊時，I1 → O1 和反向 O1 → I1 都可讀到已包含 I2 訊息的 O1 表示。這個訊息傳遞發生在路口內，依據的是車道連接。

現有的 `graph_v3_local_node_updates: true` 會讓節點的聚合只收自己的自環。正向邊和反向邊仍執行 edge update，最後仍用正向邊和兩端節點評估相位。這個開關適合比較「鄰接邊能否更新車道表示」的影響。 [聚合程式](../agent/dqn_graph_lane_max_reward_equivariant_v3.py#L81) · [現有 local 設定](../configs/tsc/dqn_graph_lane_max_reward_equivariant_v3_xuancheng_0403_24h_local.yml)

## 5. Graph v3 怎麼算出每個相位的 Q 值

### 5.1 取出可評分的交通移動

對每條實體正向邊，串接最後的邊向量和兩端的節點向量，再做 `Linear(96,32) → ReLU`。這會得到 `movement`，形狀為 `[B,M,32]`。反向邊和自環的訊息已透過前面的圖更新進入表示，評分時只對正向移動計一次。 [移動與相位讀出](../agent/dqn_graph_lane_max_reward_equivariant_v3.py#L103)

### 5.2 對各候選相位分組

| 在例子中 | 服務移動向量的平均 | 未服務移動向量的平均 | 服務比例 | 是目前相位 |
|---|---|---|---:|---:|
| 候選相位 0 | `(m1+m2)/2` | `m3` | `2/3` | 1 |
| 候選相位 1 | `m3` | `(m1+m2)/2` | `1/3` | 0 |

此處 m1、m2、m3 各是一條移動的 32 維向量。程式以遮罩乘上移動向量後加總，再除以組內移動數。若組內沒有移動，分子是零，分母由 `clamp_min(1)` 保護，得到零向量。服務比例是「放行的正向 lane link 數 ÷ 所有正向 lane link 數」。一條進入車道可連到多條出口車道，因此這個比例和獨立車道數、車輛數、綠燈秒數是不同量。

將這四欄串起來得到 `[B,A,66]`，即 `32 + 32 + 1 + 1`。每個候選相位都通過**同一個** `Linear(66,32) → ReLU → Linear(32,1)`。共用評分可在同一路口內用相同規則評估不同相位。將候選相位順序一致地重排時，輸出也會按同一順序重排。每個路口仍有自己的 agent 和模型權重。

### 5.3 Dueling 組合

`value_head` 先取路口所有車道節點的平均向量，用 `32 → 32 → 1` 產生整體狀態價值 `V(s)`。上一步的 `advantage_head` 則為每個候選相位產生 `Adv(s,a)`。

```text
Q(s,a) = V(s) + Adv(s,a) - mean_a(Adv(s,a))
```

同一個狀態的 `V(s) - mean_a(Adv)` 會等量加到各相位。假設 `V=-10`、兩個優勢值是 `[3,-1]`，平均是 1，Q 就是 `[-8,-12]`，選相位 0。**在一次固定 forward 裡，Q 和 advantage 的相位排名相同。** Dueling 會改變 Q 值的參數化及訓練，讓 `V` 學同一狀態下各動作共通的價值，優勢分支則學彼此的差異。最終動作是索引 `0…A-1`，CityFlow 再以 `self.phases[action]` 對應實際相位，並處理黃燈。 [Dueling 程式](../agent/dqn_graph_lane_max_reward_equivariant_v3.py#L119) · [CityFlow 動作執行](../world/world_cityflow.py#L142)

## 6. 從 Flat 到 v3，哪些程式實際被換掉

v3 的繼承鏈如下。各層帶入的功能以實際覆寫方法為準。

```text
DQNAgent
  → DQNLaneMaxRewardAgent
    → DQNGraphLaneMaxRewardFullStateAgent
      → DQNGraphLaneMaxRewardAgent
        → DQNGraphLaneMaxRewardPhaseEquivariantAgent
          → DQNGraphLaneMaxRewardEquivariantV2Agent
            → DQNGraphLaneMaxRewardEquivariantV3Agent
```

| 需要追的改動 | 實作位置與分工 |
|---|---|
| 將向量換成圖觀測 | 圖基底的 `get_ob()` 改為回傳 `_dynamic_graph_state()`。v3 覆寫 `_dynamic_graph_state()`，產生正規化的兩欄節點特徵。 |
| 將 replay 中的觀測整理成 batch | 圖基底的 `_batchwise()` 呼叫 matched 版本的 `_network_input()`，堆疊節點，並由各筆相位重建邊旗標及相位 one-hot。 |
| 加入候選相位遮罩 | Phase-Equivariant 層的 `_init_action_edge_mask()` 建立每個相位對正向邊的遮罩，v2 同一方法另外建實體正向邊遮罩。 |
| 換掉輸出 Q 的神經網路 | v3 的 `_build_model()` 建立 `DuelingPhaseEquivariantGraphQNet`，由 v2 的 `_q_values()` 丟入圖、遮罩和 batch。 |
| 從 v2 改成 v3 | v3 固定設定寬度 32、每層各用一組權重、殘差後用 ReLU，使用容量比來保留壅塞程度。v2 是接近 Flat 參數量的寬度搜尋、各輪共用更新權重且使用 LayerNorm。 |
| 掛進訓練入口 | 類別透過 `Registry.register_model` 註冊，`agent/__init__.py` 匯入。Trainer 依 CLI 的 `-a` 建 agent，YAML 提供模型、訓練和路網參數。 |

即使繼承鏈經過 `FullStateAgent`，v3 的節點和邊輸入走的是 v3、matched 版本的覆寫。定位下游車流或排隊特徵時，應以第 3 節的張量為準。有些初始化 log 仍印出 `Matched graph parameters`，那是繼承的訊息。v3 的 `_build_model()` 直接用設定寬度，沒有呼叫匹配參數量的搜尋。 [模型匯入](../agent/__init__.py) · [Trainer 建立 agent](../trainer/tsc_trainer.py#L102) · [v3 建立網路](../agent/dqn_graph_lane_max_reward_equivariant_v3.py#L148)

## 7. 同一套 reward 和 DQN，仍有訓練條件差異

**Lane-Max reward** 是兩者共用的。模擬器每步先用「進入車道平均等待車輛數 × −12」做基礎 reward，再扣除最嚴重車道的飽和懲罰。在每個模擬步，車道容量比達 0.85 開始記飽和，已飽和時容量比低於 0.70 才解除。超過 30 秒後，每條飽和車道的懲罰為 `12 × ((飽和秒數−30)/60) × 容量比`，取最大值後限制在 10。Trainer 把同一個決策區間內的 rewards 取平均存入 replay。「Lane-Max」的 max 在這裡指最嚴重車道的懲罰。 [基礎 reward](../agent/dqn.py#L120) · [Lane-Max 懲罰](../agent/dqn_lane_max_reward.py#L75) · [決策與 replay](../trainer/tsc_trainer.py#L206)

**DQN 更新** 都抽樣 replay，使用 `y = r + γ × max_a Q_target(s_next,a)`。兩者先取得無梯度的整列 Q 值，只把實際執行動作那一格換成 `y`，再對整列計算 MSE。兩者皆用 RMSprop、梯度裁切及定期複製 online 權重至 target network。現有 replay 的 tuple 沒有保存呼叫端送來的 `done`，因此原式沒有 terminal mask。現有 DQN checkpoint 儲存的是 target network 權重。 [Flat DQN 更新與存檔](../agent/dqn.py#L201) · [v3 DQN 更新](../agent/dqn_graph_lane_max_reward_equivariant_v3.py#L209)

| 設定 | Flat 基準 | Graph v3 |
|---|---:|---:|
| 探索 epsilon 初值／衰減／下限 | `0.1 / 0.995 / 0.01` | `0.2 / 0.9995 / 0.02` |
| 隱藏寬度 | 20 | 32 |
| 單路口參數量 | 約 561–1,108，依觀測和相位數而變 | 21,122，在目前寬度及兩層設定下 |
| 常用訓練設定 | batch 64、replay 5,000、`γ=0.95`、warmup 1,000 次決策、target 更新間隔 10 次決策 | 同左 |

Flat 的 epsilon 在還高於下限時直接乘衰減係數，最後一次可能略低於下限。v3 用 `max(epsilon_min, epsilon * epsilon_decay)` 夾到下限。探索安排會改變 replay 裡的經驗，因此即使固定 flow 和訓練回合，也要考慮這項差異。 [Flat 設定](../configs/tsc/dqn.yml) · [共用設定](../configs/tsc/base.yml) · [v3 設定](../configs/tsc/dqn_graph_lane_max_reward_equivariant_v3_xuancheng_0403h20.yml)

既有 h20 單流量實驗中，兩個模型各使用一個訓練 checkpoint，再用 3 個模擬器種子評估。Graph v3 在五個流量的平均 travel time 和完成率都較好。例如 4/7 h10 的 travel time 由 425.54 秒降到 310.94 秒，完成率由 79.90% 升到 90.64%。這組資料支持「完整 v3 設定在該次比較表現較好」。單項機制的影響仍需用控制變因的重訓來驗證。 [既有結果](../analysis/xuancheng_graph_dqn_versions_comparison/README.md)

## 8. 要拆出提升來源，可以怎麼修改

下面是可直接對照原始碼的改法。每個變體以原模型為起點，單獨套用該項修改後重訓。Flat 變體可放在新 agent 檔案，繼承 `DQNLaneMaxRewardAgent`，用獨立的 `Registry.register_model(...)` 名稱並加入 `agent/__init__.py`。Graph 變體可用預設值等同現行行為的 YAML 開關。實驗請為每個變體保留自己的 config、`--prefix` 和 checkpoint。

### 8.1 只給 Flat 加上容量正規化

可新增 `agent/dqn_lane_max_reward_normalized.py`，使用 `self.local_lanes` 和 `self.lane_capacity` 建對照表，再依 **generator 的實際車道順序**排出除數。補零欄位不參與計算。因為 replay 也從 `get_ob()` 收資料，訓練和決策都會拿到相同格式，網路的輸入與輸出大小維持原樣。

```python
import numpy as np

from common.registry import Registry
from .dqn_lane_max_reward import DQNLaneMaxRewardAgent


@Registry.register_model('dqn_lane_max_reward_normalized')
class DQNLaneMaxRewardNormalizedAgent(DQNLaneMaxRewardAgent):
    def get_ob(self):
        obs = super().get_ob()
        lane_ids = [lane for road in self.ob_generator.lanes for lane in road]
        capacity_by_id = dict(zip(self.local_lanes, self.lane_capacity))
        capacities = np.asarray(
            [capacity_by_id[lane] for lane in lane_ids], dtype=np.float32
        )
        n = len(lane_ids)
        obs[:, :n] = np.clip(obs[:, :n] / capacities, 0.0, 2.0)
        return obs
```

在 `agent/__init__.py` 加上 `from .dqn_lane_max_reward_normalized import DQNLaneMaxRewardNormalizedAgent`。YAML 用原 Flat 設定為基底，覆寫 `model.name: dqn_lane_max_reward_normalized`，CLI 傳 `-a dqn_lane_max_reward_normalized`。比較原始 Flat 和這個版本，可估計同一個 MLP 在使用相對容量與裁切後的差異。若想分開測裁切與正規化，還可多一組只除容量。 [Flat 觀測](../agent/dqn.py#L107) · [容量表](../agent/dqn_lane_max_reward.py#L37)

### 8.2 用同參數量級的 Flat 做對照

可把 `DQNNet.__init__()` 改成接受 `width=20`，三個線性層依序使用 `Linear(input_dim,width)`、`Linear(width,width)` 和 `Linear(width,output_dim)`。`_forward()` 繼續呼叫相同三個層。將下面的 `_build_model()` 放在另一個 Flat 子類裡，父類會用它建立 online 和 target 網路。每個路口用自己的輸入和相位尺寸搜尋寬度，公式含 bias。

```python
def _build_model(self):
    input_dim = self.ob_length
    action_dim = self.action_space.n

    def parameter_count(width):
        return (
            (input_dim + 1) * width
            + (width + 1) * width
            + (width + 1) * action_dim
        )

    width = min(range(1, 257), key=lambda w: abs(parameter_count(w) - 21122))
    return DQNNet(input_dim, action_dim, width=width)
```

子類所在檔案從 `.dqn` 匯入 `DQNNet`。原 Flat 與加寬 Flat 的比較能估計多給 MLP 容量的影響。加寬 Flat 與 v3 的比較則能減少參數量差異，仍要一起控制 epsilon、flow 和訓練回合。 [現有 Flat 網路](../agent/dqn.py#L316)

### 8.3 分別關掉 Graph v3 的局部機制

| 想測的機制 | 具體修改 | 結果應如何解讀 |
|---|---|---|
| **容量比和裁切** | 在 v3 的 `__init__` 讀取 `graph_v3_normalize_counts`，預設 `true`。在 `_dynamic_graph_state()` 先組成 raw 進入車道 counts，開啟時才除以 `self.graph_lane_capacity` 並裁切。出口保留 0，incoming flag 仍保留。測 raw counts 時應同時關掉 2.0 裁切，避免將 2 輛以上壓成同一個值。 | 測圖架構下的輸入尺度與裁切。若想只測裁切，可另外保留容量正規化並停用 clip。 |
| **鄰接邊更新節點** | 直接使用現有 `graph_v3_local_node_updates: true`。從全日版 YAML 加這一項，可避開 local 專用 YAML 同時改存檔與診斷設定。 | 只剩自環更新節點，實體移動讀出仍可使用邊及兩端車道。 |
| **全部兩輪圖更新** | 在 v3 agent 的 `_build_model()` 傳入 `layers=0`，可透過新開關選擇，預設仍傳 `self.graph_layers`。網路中的 edge/node `ModuleList` 會變空，編碼後直接走 movement encoder。圖基底會檢查 YAML 的 `graph_message_passing_layers > 0`，所以直接把現有 YAML 設為 0 會報錯。 | 測兩輪 edge/node update 的合併效果。移動仍由正向邊及兩端車道讀出。移除兩輪也會減少參數，可搭配上一列的同參數開關解讀。 |
| **目前相位的邊旗標** | 在 v3 agent 覆寫 `_network_input()`，先呼叫 `inputs = super()._network_input(observations, phases)`，再依新開關執行 `inputs['edges'].zero_()` 並回傳 `inputs`。保留 `inputs['phase']` 與候選相位遮罩。 | 測「現在誰正被放行」直接進入圖編碼的價值。候選相位仍可依接下來想服務的移動評分。 |
| **相位的服務分組** | 在 v3 網路 `_forward()` 的讀出處，以 `movement.mean(dim=1, keepdim=True).expand(-1, phase.shape[1], -1)` 取代 `served`，`other` 和 `served_fraction` 改用相同尺寸的零張量。若要維持各相位都有獨立分數，另加相位專屬輸出權重。 | 直接拿掉分組而保留共享 head 會使多個非目前相位輸入完全相同，分數會綁在一起。因此較可用的對照是下面的「全圖平均 → 固定相位輸出」，它會同時測到讀出方式和是否共享。 |
| **共享評分位置** | 保留 `[B,A,66]` 服務分組特徵，把共用 `advantage_head` 換成含 `A` 個 `66 → 32 → 1` 評分器的 `ModuleList`。第 `a` 個只吃 `phase_features[:,a,:]`，再沿相位串起來。建構 v3 網路時要傳入 `self.action_space.n`。 | 測共用權重對相位學習的影響，取消共用會增加參數；重排相位索引時，這些獨立權重也需要一起重排。 |
| **Dueling 輸出** | 保留相位分組和原本的共享 `advantage_head`，由新開關控制最後回傳。關閉時在計算完 `advantage` 後直接 `return advantage`，讓同一個 head 直接輸出各相位 Q 值。開啟時回傳現有的 `value + advantage - advantage.mean(...)`。 | 固定同一次 forward 的分數時，兩種公式對貪婪相位的排序相同。重新共同訓練後，才可觀察 value 分支和中心化是否影響學習。 |

若要實作相位分組的固定輸出對照，可在 Graph v3 的 `__init__()` 增設 `direct_q_head = nn.Sequential(nn.Linear(2*H + A,H), nn.ReLU(), nn.Linear(H,A))`。保留兩層訊息傳遞和正向移動編碼，將 `[h.mean(dim=1), movement.mean(dim=1), phase]` 串接後送入該 head。這樣仍會輸出 `[B,A]`，且不要求各候選相位共用同一評分器。這是一個整體讀出對照，不能單獨歸因給「分組」或「共用」其中一項。 [v3 的對照修改位置](../agent/dqn_graph_lane_max_reward_equivariant_v3.py)

### 8.4 用同一個 4/3 全日 flow 排程比較

1. 用 [v3 24 小時 YAML](../configs/tsc/dqn_graph_lane_max_reward_equivariant_v3_xuancheng_0403_24h.yml) 的 `world.train_flow_files` 當共同排程。Trainer 以 `train_flow_files[e % 24]` 在每一回合前切換 flow。從零開始的 200 回合含 8 整輪再加前 8 個時段，h00–h07 各跑 9 次，h08–h23 各跑 8 次。
2. 若用 [Flat 全日 YAML](../configs/tsc/dqn_lane_max_reward_xuancheng_0403_24h_to_0405_peak.yml) 作起點，請核對兩份 YAML 的路網、資料根目錄、flow 順序、每回合長度、訓練與評估開關。現有 Flat 全日 YAML 在訓練中評估，現有 Graph 全日 YAML 關閉訓練中評估。要做配對比較，可統一設 `trainer.test_when_train: false` 和 `model.test_model: false`，完成後再用同一組流量評估。
3. 用固定的 epsilon 初值、衰減和下限做第一組對照。若連最後的下限行為也要一致，將 Flat 的衰減算式改成 `max(epsilon_min, epsilon * epsilon_decay)`，或讓兩組固定使用同一 epsilon。把 `--seed`（訓練隨機種子）和 `--world_seed`（模擬器種子）分開記錄。模型架構變更後從頭訓練，各版本在評估時載入其對應架構的 checkpoint。
4. 同一組評估流量同時比較 travel time、完成率、throughput、queue 和 delay，並分開標記「訓練排程有此 flow」和「訓練未見過此 flow」。若要比較收斂速度，使用相同訓練回合的 checkpoints 跑同一批評估 flow。直接比較不同小時的 training reward，會混入車流難度差異。

現有 Graph v3 全日版的啟動範例。從 repo 根目錄執行，使用已有 CityFlow 依賴的環境。傳給 `--sim_config` 的私有 CFG 應從同路網的 CFG 複製，避免不同 run 共用會寫入的設定。此 YAML 使用 `data/graph_v3_multiflow_workspace/`，該目錄下的 `raw_data` 需指向可存取的資料。

```bash
python -u run.py -t tsc -w cityflow \
  -a dqn_graph_lane_max_reward_equivariant_v3 \
  -n cityflow_xuancheng_graph_lane_max_equivariant_v3_0403_24h \
  --sim_config /path/to/private_cityflow.cfg \
  --config configs/tsc/dqn_graph_lane_max_reward_equivariant_v3_xuancheng_0403_24h.yml \
  --seed 42 --world_seed 0 --prefix graph_v3_24h_control_seed42
```

Flat 或新增的變體沿用相同入口，讓 `-a` 與 agent 註冊名稱一致，並換用對應的 YAML 和 prefix。輸出目錄由 `world.dir/output_data/tsc/cityflow_<agent>/<network>/<prefix>/` 組成，權重在 `model/<checkpoint>_<路口rank>.pt`。獨立評估可用 `--eval_model_dir` 和 `--eval_episode` 指定這組權重。 [參數入口](../run.py) · [輸出目錄組成](../utils/logger.py#L192) · [flow 輪替](../trainer/tsc_trainer.py#L175)
