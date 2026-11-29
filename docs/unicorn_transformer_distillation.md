# Unicorn 輸入 × Transformer 多老師策略蒸餾雛型

這個雛型實作「各 network × flow 的 RL 專家 → 統一表示 → 一個共享 ML student」。
student 用監督式學習模仿專家，不需要在預訓練階段跑 RL。
目標是讓同一組權重能接收不同路口結構，並測試跨 flow／network 的控制能力。
**能接收不同形狀的輸入，和已證明跨 network 控制有效，是兩件不同的事。**

程式在 `traffic_distill/`，沒有修改目前的 RL agent、訓練器或宣城設定。
原始 rollout 日誌通常只有 episode 指標，無法直接還原同一時刻的 movement 狀態與完整老師輸出；
需載入 checkpoints 做 demonstration rollout，使用附帶的 collector 記錄資料。

## 1. 已建好的架構與用途

```mermaid
flowchart TD
    A[各 network × flow 的 RL checkpoints] --> B[共同驗證指標選老師]
    C[當下與過去 movement 狀態] --> D[共享特徵投影 + 時間 Transformer]
    E[車道物理特徵 + 路口結構] --> D
    D --> F[movement self-attention]
    G[phase–movement 矩陣] --> H[各 phase 的服務／未服務 movement 聚合]
    F --> H
    H --> I[phase self-attention + cross-attention]
    F --> I
    I --> J[共享 phase 評分器 + 合法動作 mask]
    B --> K[同狀態 teacher Q／policy／action]
    K --> L[尺度校準 + 蒸餾 loss]
    J --> L
```

| 實作元件 | 功能 | 為什麼需要 |
|---|---|---|
| movement token | 一個 incoming lane → outgoing lane 的连接是一個 token | 避免把固定車道編號當成所有路網共同的語意 |
| 狀態 MLP + 車道物理特徵投影 | 將 8 維交通狀態與 4 維車道特徵映射成 64 維 | 保留壅塞程度、下游條件、道路尺度 |
| 時間 Transformer，1 層 | 每個 movement 讀取最近最多 4 次決策觀測 | 區分持續壅塞和短暫車流、利用過去資訊辨認需求變化 |
| movement Transformer，2 層 | movement 之間交換資訊 | 評估整個路口各方向的競爭與下游阻塞 |
| phase query | 聚合 phase 服務與未服務的 movement，附上兩邊數量 | 讓模型知道候選動作的實際意義，並保留負載規模 |
| phase decoder，1 層 | phase 彼此 self-attention，再對 movement cross-attention | 比較候選方案，對每個 phase 讀取相關交通條件 |
| 共享評分 head | 每個 phase 輸出 1 個 logit | 相同權重能處理不同 phase 數；輸出不是固定 8 類分類 |
| padding／legal mask | 在 attention、選動作和 loss 中排除 padding／不允許動作 | 不讓補零或無效 action 影響決策 |
| 場景平衡抽樣 | 依 network × flow 資料筆數的倒數抽樣 | 避免大路網／長軌跡完全主導訓練 |

預設 `d_model=64, nhead=4, dropout=0.1`，共有 **243,713 個參數**。
這是可調整的工程起點；未宣稱比所有 DQN 專家更小或推論更快。
時間位置編碼只描述「距現在幾次決策」，movement／phase 不使用 ID embedding。
phase 重排時輸出會同樣重排；movement 重排且同步調整 incidence columns 時，輸出不變。
每筆樣本只預測歷史窗末端的動作，窗內沒有未來資料，因此時間 attention 不需要 causal mask。

## 2. Unicorn 輸入如何對應到 CityFlow

Unicorn 的共同表示包含 movement 狀態與 phase–movement 對應。原 UTR 使用 MLP、GRU 和 phase-conditioned cross-attention；
本雛型改成 movement token 與時間／空間 Transformer，並非原演算法重現。
原文的鄰居動作資訊進入 critic；本版沒有加入這種 privileged input。
來源：[Unicorn，§IV-A／IV-B／IV-D](https://arxiv.org/html/2503.11488v2)。

每筆未 padding 的樣本：

| 欄位 | 維度 | 內容 |
|---|---|---|
| `states` | H × M × 8 | 由舊到新的 movement 觀測 |
| `movement_static` | M × 4 | 進／出 lane 長度除 100 m，进／出最高速除 15 m/s |
| `phase_movements` | P × M | phase 允許哪些 movement 的 0/1 矩陣 |
| `phase_mask` | P | 可選候選為 true；不包含 batch padding |
| `topology` | 7 | 進／出平均長度、速度、lane 數，加上 movement 數 |
| `context` | 2 | 當前實際 phase 已持續秒數 / 60、決策間隔秒數 / 10 |
| `phase_ids` | P | 對應原 simulator phase ID；只用於資料對齊和執行，不餵給模型 |

`states` 的 8 個 channel：

| index | 特徵 | 本版規範 |
|---|---|---|
| 0 | movement 現在是否可通行 | 依 `inter._current_phase` 的真實 simulator phase；不使用黃燈期間可能過時的邏輯 phase |
| 1、2 | 進／出 lane 排隊車數 | 除以各 lane 的估計 storage capacity |
| 3、4 | 進／出 lane 移動車數 | `max(total − queued, 0)`，再除以 capacity |
| 5、6 | 進／出 lane occupancy proxy | `clip(total × 5 m / lane_length, 0, 1)` |
| 7 | 下游 lane 是否接到受控號誌 | 靜態 0/1；不是鄰居現在是否綠燈；邊界／無控制器為 0 |

`capacity = max(lane_length / 7.5 m, 1)`。長度取完整 road polyline，未扣除 intersection width。
數量比值允許超過 1，保留超飽和訊息；occupancy proxy 才限制在 [0,1]。
這些物理尺度固定，不使用測試集最大值或 target flow 平均值來正規化。

`topology` 順序固定為：進路平均長度 / 100、進路平均速限 / 15、進 lane 數 / 10、movement 數 / 20、
出路平均長度 / 100、出路平均速限 / 15、出 lane 數 / 10。
沒有使用 network ID、intersection ID 或 phase-setting type 的 one-hot；這是本版的簡化設計。

**測量差異必須保留：**本 adapter 用全 lane 車數，不是原論文的 detector 測量；
occupancy 是車長估計的空間佔用代理值，也不是原文感測器 occupancy。
共享轉向 lane 的車数會在多個 movement token 重複，並未取得真實每個轉向需求。
本版保留 roadLinks 的 lane-link tokens，也保留既有 World 暴露的空 phase，確保老師 action 對齊。
資料／checkpoint 都帶 `feature_schema="unicorn_cityflow_proxy_v1"`，防止不同定義靜默混用。

## 3. 如何決定「RL 的最好答案」

預設 `teacher_mode=best`：每個 network × flow 先在獨立驗證 rollout 上比較老師，
以相同控制週期、模擬條件和共同指標定出 `quality`，越高越好。
可以是通過 throughput／spillback 門檻後，再用 `−平均 travel time` 排序；
具體指標要在實驗前固定，不要直接比較各自不同定義的 reward。
同場景的 teacher quality 應固定沿用，不要拿某個 state 的最高 Q 當作 quality。

這個流程可以先對每個场景挑出一位老師，收集它的 demonstrations，再混合所有場景訓練 student。
**前面討論曾把「每個 episode 評估選最佳 policy」說得過於否定；它其實是合理且容易驗證的 MVP。**

`teacher_mode=mixture` 則先把各老師輸出轉成分布，再根據 quality 做 softmax 權重混合。
quality 的單位會影響 `quality_temperature`；預設值 1 不適合直接套用所有秒數量級。
每筆樣本的多個老師必須讀取**同一時刻、同一個 world state**，各自用自己的 observation generator。
不得把不同 teacher rollout 的「第 100 步」當作同一狀態；teacher queries 不得推進模擬器。
collector 會檢查時間、phase 及 phase IDs，但仍需要使用者確保 checkpoints／teacher world 對應正確。

若想做到「每個 state 選出實際效果最好的動作」，需要從同一 simulator snapshot 分支 rollout，
固定需求／隨機條件及後續控制規則，再以共同指標比較；這個反事實搜尋器不包含在本版。
逐路口拼接不同老師也可能打亂它們原先的協調策略，必須另外做閉環測試。

## 4. 損失函數與選擇原因

不同 reward、discount 或訓練尺度的 Q 不應直接混合或做跨老師 raw-Q MSE。
本版使用 **masked KL 蒸餾 + 有條件的 hard-action cross entropy**。
方法依據是 [Policy Distillation](https://arxiv.org/abs/1511.06295) 的跨專家策略轉移，
以及 [Hinton 等人的蒸餾方法](https://arxiv.org/abs/1503.02531) 的雙端溫度與 soft／hard 目標。
以下公式是本雛型的組合設計，不是聲稱逐式照抄其中一篇。

對老師 e，在合法動作集合 A(s) 上：

\[
\widetilde Q_e(s,a)=\frac{Q_e(s,a)-\operatorname{mean}_{b\in A(s)}Q_e(s,b)}{c_e},\quad
p_e^\tau(a|s)=\operatorname{softmax}_{a\in A(s)}(\widetilde Q_e(s,a)/\tau).
\]

`c_e` 是固定正尺度，以 training／calibration states 的 action-centered Q variance 平均後開根號取得，
可用 `losses.estimate_q_scale`。每個 checkpoint／專家需保存自己的 scale 與來源；
不能在最後測試 network 上重新校準。Q 差距縮放只能處理尺度，**不會證明老師信心正確**。
與每筆 state 都重新除以自身 std 相比，固定尺度不會刻意把每一筆微小差距都放大成同等強烈的偏好。

\[
p_T^\tau=\sum_e w_e p_e^\tau,\qquad
p_\theta^\tau=\operatorname{softmax}(z_\theta/\tau).
\]

best 模式的 w 只對最高 quality 老師取 1；mixture 模式使用 `softmax(quality / quality_temperature)`。
已有 policy probabilities 的老師，以 `p^(1/τ)` 再正規化得到溫度分布。

\[
\mathcal L=\tau^2\mathrm{KL}(p_T^\tau\Vert p_\theta^\tau)
 +\lambda_{CE}\,g(s)\,[-\log p_\theta^{1}(a_T^*|s)].
\]

`a_T*` 取老師／混合分布在 τ=1 的 argmax。
`g(s)` 只有在 τ=1 分布前兩名差距大於 `hard_margin` 時為 1，避免平手時強迫選任意 action。
單一合法 action 也可納入，loss 自然為 0。
這個 gate 只是避免模糊 hard labels，不代表 entropy 或 Q gap 是經校準的可靠度。

預設 `τ=2、λCE=0.2、hard_margin=0.05`，都是待調整的起點。
KL 保留「第二名也接近第一名」的訊息；CE 補強明確的選擇，真實 label 仍只是老師 pseudo-label。
padding／不合法動作的機率與 loss 貢獻固定為零；loss 使用 batch mean，梯度 clip=1。

**若只有 action：**使用 τ=1 的普通 CE；多個 action 老師的混合則是 soft-label CE。
不捏造 Q 值，也不把 hard labels 當作有完整 soft information。
同時有 Q 和 action 的 mixture 可用 KL，但輸入資訊豐富程度不同，實驗要獨立比較。

本版未加入 raw-Q MSE、next-state prediction loss、contrastive identity loss 或 PPO loss。
前者需要更強的價值尺度一致性；預測 loss 需要可靠的 transition/action 對齊資料；
其他輔助目標是否改善跨 network 也應靠 ablation 判斷。

## 5. 直接執行

只需 Python、NumPy、PyTorch。已在本機 Python 3.9 / PyTorch 1.13 CPU 測試，
以及現有 `tsc` 容器的 PyTorch 2.4 做實際 CityFlow 輸入檢查。
下列命令在 `LibSignal` 根目錄執行，`python` 換成安裝 PyTorch 的 interpreter：

```bash
python -m unittest traffic_distill.test_core traffic_distill.test_integration -v
python -m traffic_distill.train --demo --output data/output_data/tsc/distill_demo_v1
```

demo 會建立明確標記為 synthetic 的 JSONL、`config.json`、`metrics.json`、`best.pt`。
這些 teacher scores 是可學習的壓力規則產生，**不是既有 RL 模型或交通效果實驗**。
預設只跑 3 epochs；要觀察較明顯收斂可加 `--epochs 20 --dropout 0`。
輸出目錄必須不存在或為空，避免覆蓋已有實驗。

此主機已存在可用 interpreter：

```bash
/home/m153040019/Unicorn/Unicorn/.venv/bin/python -m traffic_distill.train \
  --demo --output /tmp/my_distill_demo
```

訓練真實 demonstrations：

```bash
python -m traffic_distill.train \
  --train data/distillation/train.jsonl \
  --val data/distillation/val.jsonl \
  --split-by network --teacher-mode best \
  --epochs 20 --batch-size 16 --output data/output_data/tsc/distill_real_v1
```

`--split-by flow` 用於已知 network 的新 flow；`--split-by episode` 只檢查新 rollout，不能宣稱跨場景。
任何模式都禁止同一 network × flow × episode 同時出現在 train／val。
同一次 run 的所有路口與重疊時間窗必須使用同一個 episode_id。
若一個 run 中間換 flow，需有額外實驗管理保證不把共享歷史窗切到兩邊。
trainer 依 validation **每場景等權平均的 teacher KL** 選 checkpoint；這是模仿指標，不是交通 reward。

## 6. 真實 demonstration 與部署介面

`CityFlowMovementAdapter` 直接接受既有 `World`；`DecisionCollector` 可以放進獨立的 evaluation／collection loop。
以下是整合範例，`world`、`teacher_pools`、`calibrated_scales`、`validation_quality` 必須先由實驗建立，
不能把範例品質當作已測量結果：

```python
from traffic_distill.cityflow import CityFlowMovementAdapter
from traffic_distill.collector import AtomicJSONLWriter, DecisionCollector, query_q_teacher

# teacher_pools[iid] 是 (teacher_id, 已載入 checkpoint 的 agent) 清單。
# 全部 agent 指向同一個 frozen world，並沿用各自原始的 observation generator。
adapter = CityFlowMovementAdapter(world, history_length=4, action_interval_seconds=10)

def query_teachers(iid, observation):
    return [query_q_teacher(
        agent, teacher_id,
        scale=calibrated_scales[teacher_id],
        quality=validation_quality[teacher_id],
        expected_phase_ids=observation["phase_ids"],
        quality_source="validation experiment ID and metric definition",
    ) for teacher_id, agent in teacher_pools[iid]]

with AtomicJSONLWriter("data/distillation/one_run.jsonl") as writer:
    collector = DecisionCollector(adapter, writer, network_id="xuancheng",
                                  flow_id="0403h00_odr", episode_id="teacher0_simseed0_run0")
    # 在每個決策步、執行動作前：
    records = collector.capture(step=0, teacher_query=query_teachers)
    # 再由既有 rollout loop 執行 behavior teacher 的 joint actions、world.step(...)。
    # 後續 capture 的 step 必須遞增；新 episode 使用新的 collector 並 adapter.reset()。
```

內建 `query_q_teacher` 支援 DQN、DQNSpillback、PressLight 的 Q 輸出，關閉 epsilon／gradient。
CoLight 需要在整個圖上一次 query，再將各路口輸出映射到相同 phase_ids，透過自訂 callback 接入。
**DQNSpillbackGuard 的最終動作可能被 guard 修改**：必須提供 final selected `executed_action`，
本 helper 會記成 action-only 標籤；不會把未經 guard 的 Q argmax 假裝成最終行為。
老師本身的安全規則需要在 student 部署端保留，光靠模仿沒有強制規則保證。

單筆老師格式例如：

```json
{"id":"dqn_seed0_ckpt200","kind":"q","values":[-8.0,-6.0],"quality":-140.2,
 "scale":2.5,"phase_ids":[1,2],"quality_source":"held-out calibration runs, negative mean travel time"}
```

以上數字只是格式示例。最外層 record 還包括 network_id、flow_id、episode_id、intersection_id、step、
輸入 tensors、feature_schema，以及這個 `teachers` 清單。`data.validate_record` 會檢查形狀／有限值／對齊。

部署時不需要老師：

```python
from traffic_distill.policy import StudentPolicy

adapter = CityFlowMovementAdapter(world, history_length=4, action_interval_seconds=10)
policy = StudentPolicy.from_checkpoint("data/output_data/tsc/distill_real_v1/best.pt", adapter)
policy.reset()  # 每次 simulator reset／新 flow episode 也要清歷史
actions = policy.act(world.intersection_ids, step=0)
for _ in range(10):
    world.step([actions[iid] for iid in world.intersection_ids])
```

輸出是 **local action index**，World 會依 `inter.phases` 轉成 simulator phase ID 並處理 clearance。
若有 min-green 等限制，將每個路口的 legal mask 傳入 `phase_masks`；本模型不自行制定號誌安全規則。
decision interval 與 teacher demonstrations 必須一致；checkpoint schema 不足以取代這項實驗配置檢查。

## 7. 已驗證範圍與下一階段實驗

已測試 movement permutation invariance、phase permutation equivariance、padding 不變性、
不合法 action mask、單 phase 的有限 loss／gradient、不同 M/P 的相同權重推論、
Q 平移／配套尺度變換、動作／policy 標籤、phase 對齊拒絕、episode／network leakage 拒絕、
collector 同狀態檢查，以及 checkpoint 重載推論。

使用暫存 config、關閉 replay、獨立 CityFlow engine 在宣城跑了 10 simulation steps 的介面檢查：
**119 個路口，M=2～73、P=1～8，batch [119,2,73,8]**。這不是控制效果評估。
原路網包含空 phase；有些路口依既有 World 映射甚至只有空 candidate。
本版保留原 action 空間並記錄 `empty_candidate_phase_ids`，不替使用者修改原始路網。
正式實驗應獨立審核這些 signal-plan 定義，避免把場景問題歸因於蒸餾模型。

下一階段採 train／validation／final test 三組：

1. 先在多個已訓練 flow 收集專家資料，比較單老師、best-per-scenario 與 mixture。
2. 保留完整 flow 做跨流量驗證，並保留完整 network 及其所有 flow 做最後 zero-shot 測試。
3. 用 validation 調 temperature、CE 權重、history 長度與模型大小；final test 不參與 teacher selection／scale calibration。
4. 比較 raw-input MLP、相同 universal-input MLP、無 history Transformer、完整 student，分離表示與模型的效果。
5. 在 student 自己控制的閉環模擬下報告 travel time、queue、throughput、spillback 與多 seeds；agreement 高不能替代控制效果。
6. 若累積偏差明顯，再加入 [DAgger](https://proceedings.mlr.press/v15/ross11a.html)：讓 student 走訪狀態、請老師重標註。
   若用到最後測試 network 的老師或進行微調，該組结果應另標 adaptation，不算 zero-shot。

目前完成的是可訓練、可收集／讀取 demonstration、可載入部署的研究原型；尚未用你的真實 RL 軌跡訓練 student，
也尚未驗證它勝過單場景 RL、Unicorn 或能跨 network 保持控制品質。
