# X1 对接 Amazon FAR Ora 9B（`methods.ora`）

`methods.ora` 100% 构建在 `x1_core`（`x1_core.kinematics`、`x1_core.trajectory`、`x1_core.protocol.receipts`、`x1_core.services`）之上，通过标准回环 HTTP 接口（默认 `http://127.0.0.1:18766`）与本机 Robot Client 通信，**与 `methods.roboapi` 完全解耦（零跨方法导入）**。

## 模块结构

| 模块 | 职责 |
|---|---|
| `_upstream.py` | 唯一上游 Ora 源码加载器（通过 `ORA_SOURCE` 或 `third_party/ora` 挂载）与 `configs/calibrations/ora_frames.json` 解析 |
| `bridge.py` | Ora v6 流式协议单步预览、`(160, 180, 1120, 720)` 头摄裁剪、`closure = 1 - opening` 状态编码与 `Anchor` 相对动作解码 |
| `operator_session.py` | `X1Station` / `Client`：观测采集、15 秒瞬态 409 重取与 `target_unreachable`/`observation_unavailable` 0 步回执透传 |
| `playground_view.py` | 本地 `127.0.0.1:8770` Ora Playground 实时大图、回执面板与 5 FPS 录制扩展 |
| `feedback.py` | 只读尾部解析 `execution.jsonl` 生成双臂残差与 IK 误差摘要 |
| `recording.py` / `recording_view.py` | 独立 5 FPS `1920x1080` 评审录像（默认输出至 `<repo>/data/ora/recordings`） |
| `serve_sglang.sh` | H20 SGLang 流式推理服务启动脚本（端口 `18372`） |
