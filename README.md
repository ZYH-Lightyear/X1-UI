# X1_SkydiveUI

Knowin X1 双臂机器人网页控制界面（`X1 Control`）、Astra 视觉闭环控制工具以及底层零侵入 SSH 通信、深度视觉与运动学底座（`x1_core`）。支持手板 3（`x1_311_v3` / HB200s）与手板 2（`x1_106_v2` / HB100s），默认禁用运动下发以保障安全。

## 1. 环境安装与真机 SSH 连接

```bash
# 安装 Python 3.11+ 虚拟环境与依赖（开箱即用，无需额外前端构建）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 建立真机 SSH 复用连接（全程不在机器人文件系统写入任何文件）
# 手板 3：x1_311_v3 (robot-311-hq)
ssh -MNf -o ControlMaster=yes -o ControlPersist=8h -S /private/tmp/x1-311.sock root@192.168.80.99

# 手板 2：x1_106_v2 (robot-106-hq)
ssh -MNf -o ControlMaster=yes -o ControlPersist=8h -S /private/tmp/x1-roboapi.sock root@192.168.88.30
```

## 2. 启动 X1 Control 网页控制台（`http://127.0.0.1:8787`）

```bash
.venv/bin/python -B -m apps.control_hub.server --robot x1_311_v3
```

浏览器打开 `http://127.0.0.1:8787/` 即可使用：
- **人工点动与屏幕控制**：支持人工操作或 Skydive / Astra 直接接管屏幕，提供世界系（`base_link`）与末端局部系步进点动（`1–100 mm`、`1°/5°/15°`）、夹爪开合及独立高优急停通道。
- **三视角实时画面与录像**：实时推流头部及左右手腕相机，支持浏览器端 WebM 录像（默认保存至 `~/Movies/X1 Control/`），并通过 `GET /monitor` 为本地 Python 脚本共享实时画面与关节状态。

## 3. Python API / Astra 控制与深度工具

**Python 直接感知与控制（`X1RobotBackend`）**：默认 `live=False` 仅预览指令，传入 `live=True` 执行真机运动：

```python
from x1_core.backend import X1RobotBackend

with X1RobotBackend("x1_311_v3", live=False) as robot:
    img = robot.look("head", grid=True)                   # 获取带像素坐标网格的头部画面
    spot = robot.to_world("head", (320, 240))             # 头部对齐深度图反投影至三维坐标 (m)
    robot.goto("left", spot.xyz, pitch=90, yaw=180, roll=0, dry_run=True)
    robot.gripper("left", "open", dry_run=True)           # 夹爪控制 ("open" / "close" 或开度)
```

**Astra VLM 闭环与离线深度反投影（`methods.pear`）**：

```bash
# 采集头部 + 双腕同步 RGB-D 观测包（只读无运动）
.venv/bin/python -B -m methods.pear.cli --robot x1_311_v3 capture --out /tmp/x1_obs

# 将观测包内像素 (u, v) 反投影至机器人基坐标系 base_link 三维点
.venv/bin/python -B -m methods.pear.pixel_to_3d /tmp/x1_obs/head 320 176 --base

# 运行 Astra (OPENAI_MODEL=gpt-6-astra) 闭环任务（不加 --execute 为安全预览）
.venv/bin/python -B -m methods.pear.cli --robot x1_311_v3 run \
  --provider openai --task "把水瓶扶正" --out /tmp/x1_run --execute
```

## 4. 机型切换与诊断测试

所有工具均通过 `--robot x1_311_v3`（手板 3）或 `--robot x1_106_v2`（手板 2）切换机型（也可设置环境变量 `X1_ROBOT`）：

```bash
# 检查机型配置、本地服务端口与 SSH Socket 连接状态（只读诊断）
.venv/bin/python -B scripts/x1ctl.py status

# 运行离线单元测试套件（不连接物理机器人）
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -v
```

## 5. 目录说明

- `configs/`：机器人硬件配置（`robots/`）、21 自由度运动学模型、相机外参与服务端口配置（`services.json`）。
- `src/x1_core/`：核心底座（协议编解码、零安装 SSH/WebSocket 通道、正运动学、深度相机标定反投影与 `X1RobotBackend`）。
- `apps/control_hub/`：`X1 Control` 网页控制台、`camera_gst` 视频流服务与 `/monitor` 状态复用接口。
- `methods/pear/`：Astra VLM 闭环控制 CLI 与离线 RGB-D 像素转三维工具。
- `scripts/x1ctl.py`：本地端口、机型参数与 SSH 链路状态检查工具。
- `docs/`：X1 / HB200 真机连接与 KSystem 运维参考文档（见 [docs/X1-HB200-operations.md](docs/X1-HB200-operations.md)）。
