# X1 PEAR 快照与 VLM 推理桥接（`methods.pear`）

`methods.pear` 基于 `x1_core`（`x1_core.profile`、`x1_core.protocol.wire`、`x1_core.protocol.native`、`x1_core.kinematics.cameras.pixel_to_3d`、`x1_core.remote.ssh`）提供三路 RGB-D 快照采集、OpenAI Responses / PEAR vLLM 动作推理与离线规划预览。

- **零硬编码地址与路径**：所有机器人 SSH、Manipulation Token 路径及 App 端口均由 `--robot`（默认 `x1_106_v2`）从 `configs/robots/` 加载。
- **默认零运动**：`status`、`capture`、`infer`、`plan` 及不带 `--execute` 的 `run` 均不会向 KSystem 发送任何运动指令；仅 `run --execute`（且已配置 `workspace_base_m`）允许执行。

## 常用命令

```sh
.venv/bin/python -m methods.pear.cli --robot x1_106_v2 status
.venv/bin/python -m methods.pear.cli --robot x1_106_v2 capture --out data/pear/captures/sample-01
.venv/bin/python -m methods.pear.pixel_to_3d data/pear/captures/sample-01/left 320 176
```
