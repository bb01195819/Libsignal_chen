# Phase communication distillation student

獨立複製版：共享 Unicorn-inspired 本地 Transformer，新增依道路連接的雙向 phase-to-phase attention。
本套件不 import 原本的 `traffic_distill`，原版仍可獨立執行。

完整功能、方向定義、loss、snapshot schema、收集與部署：
[跨路口溝通版設計文件](../docs/unicorn_transformer_distillation_communication.md)。

From the LibSignal root with NumPy and PyTorch >= 1.13:

```bash
python -m unittest discover -s traffic_distill_comm -t . -v
python -m traffic_distill_comm.train --demo --output /tmp/distill-comm-demo
python -m traffic_distill_comm.train --demo --no-communication --output /tmp/distill-comm-no-messages
```

One JSONL line is an intact network snapshot. Never form neighbors from
unrelated timesteps, episodes, flows or networks. Attention uses student
candidate intents and current observations, not teacher answers/future actions.

`CommunicationPolicy.act(step, return_attention=True)` reports per-phase incoming
and outgoing neighbor attention. Attention is learned relevance, not causal
impact. The demo is synthetic and is not evidence of improved traffic control.
