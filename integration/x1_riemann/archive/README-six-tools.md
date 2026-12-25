# Riemann-RUA 27B × X1 手板 3

截至 2026-12-24，H20 上已运行 BF16 推理服务。Mac 通过 SSH 隧道提交三路实拍和双臂状态，已收到模型的 Python 工具请求。已接入自主任务循环，验证了三路图像输入、头摄定位、半速动作请求预览及本地结果回放。已在一次真机红叠蓝中执行位姿与夹爪动作，抓取未成功。详见[坐标复盘与评测](X1评测与坐标复盘.md)。

## 本地实验台与自动录像

打开 [RUA 实验台](http://127.0.0.1:8788/)。服务只读本机任务记录，关闭网页不影响录像。重开本地服务时在当前目录运行

```bash
cd /Users/zyh/knowin/x1/integration/x1_riemann
../x1_roboapi/.venv/bin/python -Bu console.py
```

- 用现有的 run_task.py 启动预览或真机任务时默认自动录制。仅记录这个入口发起的任务。可加 `--no-record` 不保存视频。需要 Mac 有 ffmpeg、X1 Control 的 8787 监看服务在线。
- 实验台首页跟随最新任务。点一轮定位到该轮推理开始，旧任务定位到工具调用。点“观测快照”查看原观测，用下方“模型输入”分别打开送到 vLLM 的 JPEG，包括网格和上轮局部放大。录像是独立采集的三摄画面，不能当成模型输入逐帧比对。选择“任务历史”后点“跟随最新”恢复自动切换。
- 推理耗时从发送请求到完整响应，首段响应为第一段非空输出。tok/s 为总输出 token 除以推理耗时，含网络和预填充。Reasoning 取自本机转发的 27B 推理服务返回字段，历史缺失处不补写。执行结果内保留原始 KSystem 回执，model_feedback 记录返回给模型的字段。
- `work/riemann-rua/task-*/` 下的 cameras.mp4 为 2 fps、1344×504、H.264 三摄无声合成视频，保留等待与重试。video.json 记录总帧数及缺帧占位数，后者不统计相机重复帧。events.jsonl 为时间线，policy.json 为协议，input-N 为模型输入，数字目录存观测。原始日志含画面和模型输出，仅保存在本机。
- 录制独立于动作线程。退出时收尾，异常中断可尝试在任务目录下运行 `ffmpeg -i capture.partial.mp4 -c copy recovered.mp4` 提取已落盘片段。强杀时最后一个片段可能丢失。磁盘不会自动清理。

## 1　检查和恢复服务

H20 工作目录为 `/mnt/data/zyh/Riemann-RUA`，对应 `/Knowin/agent_team/mnt/data/zyh/Riemann-RUA`。[上游代码 be85987](https://github.com/bl-wang1/Riemann-RUA/tree/be85987e8c27f063faabf23c9fd9efbf6927a1a5)保持原样，部署文件放在 `runs/x1/`。Ora 已停止。Riemann 用物理 GPU **0、1**，TP=2，单卡实测约 35.8 GiB。没有使用 GPU 2。服务仅监听 H20 回环地址。

```bash
ssh huoshanyun_h20
cd /mnt/data/zyh/Riemann-RUA
tmux has-session -t '=zyh-rr-serve'
curl -fsS http://127.0.0.1:18380/v1/models
tail -n 8 runs/x1/serve01.log
bash runs/x1/h20.sh probe
```

仅在服务已停、0 和 1 有足够空闲显存时重启。以下命令无需重装。

```bash
tmux new-session -d -s zyh-rr-serve -c "$PWD" \
  'bash runs/x1/h20.sh serve >>runs/x1/serve01.log 2>&1'
```

- [权重固定版本](https://huggingface.co/bolwang/Riemann-RUA-27B/tree/1274c2f9a678e8e8528a687b63132db5fcdd86d4)的 18 个分片共 50.96 GiB，含配置等 25 个文件已通过 SHA-256。索引文件哈希按下载原件计算。安装在项目独立的 `.venv`，Python 3.11、vLLM 0.34.0、torch 2.14.0+cu130、Transformers 5.22.2。保留 65,536 上下文，单请求并发，最多 16 张图。
- 如需重建，依次执行 `bash runs/x1/h20.sh download`、`bash runs/x1/h20.sh install`、`bash runs/x1/h20.sh check`。沿用该主机现有 uv 和同级 rua_gym 的只读工具环境。启动脚本在进程内设置 NCCL 单机通信和系统 libstdc++，避免 Conda 缺少 GLIBCXX_3.4.32。未修改全局依赖。
- [Native-RUA 9B RoboDojo](https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboDojo)是另一个项目的备选权重，未部署。

## 2　Mac 实拍推理

Mac 保持 [X1 Control](http://127.0.0.1:8787/) 连接 robot-311-hq。H20 不需要机器人 Token。访问模型只需一条本地端口转发。已有隧道时跳过 `bash tunnel.sh`。

```bash
cd /Users/zyh/knowin/x1/integration/x1_riemann
curl -fsS http://127.0.0.1:18380/v1/models
# 如果隧道已断开，另开终端在此目录运行 bash tunnel.sh
PY=../x1_roboapi/.venv/bin/python
"$PY" observe.py
"$PY" check_x1.py
D=../../work/riemann-rua/run-$(date +%Y%m%d-%H%M%S)
"$PY" first_turn.py --send --save "$D" \
  'Locate the small red object on the table in the head view. Call robot.find("head", at=(x,y)) with the center in actual 448 x 252 pixels.'
"$PY" inspect_turn.py "$D" --grid --continue-look
```

默认使用头摄 RGB-D 和双腕 RGB。每轮通过 SSH 读取时间戳相同的头摄彩色图和深度图，X1 Control 提供双腕画面与关节反馈。深度图保存在本机的 `head.npz`，H20 只接收三路 RGB 和双臂反馈。去掉 `--send` 可只在本地组装请求。目录含真实场景，请勿公开。

`inspect_turn.py` 只解析单次字面量调用，按需回传头摄、网格及裁剪图，在本地查找种子区域。它不会运行模型生成的 Python 或接受动作。省略 `--continue-look` 可回放已有回复。每轮使用同一份快照，换场景要新建目录。

## 3　自主任务循环

在上述 Mac 目录执行。默认预览在首次生成移动或开合请求后返回。控制器不会收到动作。

```bash
PY=../x1_roboapi/.venv/bin/python
"$PY" run_task.py '先用 measure 测量桌上蓝色方块，再用 goto 将左手移动到它正上方 12 厘米，保持夹爪开合与当前朝向。'
"$PY" check_loop.py
```

仅在获得该任务的真机授权、现场确认净空且有人能急停后，才用 `run_task.py --live '任务内容'`。这会让 27B 自主控制双臂和夹爪。躯干固定。终端 Ctrl+C 退出循环，正在等待运动回执时会从独立连接请求取消。取消成功需现场核实。X1 Control 的 Stop 只管它自己提交的动作，不能用它替代现场急停。

- Mac 向 27B 发送图像、当前双臂反馈和近期工具结果。模型选择 look、measure、goto、goto_pose、gripper 或 finish。使用结构化工具调用，不在 Mac 上运行任意模型代码。头摄给出颜色区域的像素提示和测量点的实际 RGB，模型自主选点，不替换目标。
- goto 保持姿态，goto_pose 显式指定姿态。每次通过 KSystem 提交一条请求。按本机 Compliant 默认速度的 50% 指定 0.25 m/s 和 0.785 rad/s，未改夹爪速度、机器人配置或系统保护。实际速度由 KSystem 规划。
- 动作有明确回执或被拒绝后，重新取图并推理。仅回传是否执行、是否到位、夹爪开度和抓持状态，未知字段为 null。完整回执、错误码、原始报错只写本机。没有额外的位姿、外力或重试次数阈值。客户端不自动重发动作。模型可通过 finish 自主结束。
- 相机临时故障只重试取图，推理连接临时故障只重试推理。人工暂停或取消、控制链路中断导致动作结果未知时，不继续下发。恢复前先核实真机状态。
- 每次日志保存至 `work/riemann-rua/task-*/events.jsonl`。按 sequence 留存三路 RGB、头摄深度和反馈。result 为本地记录，model_feedback 为发给模型的结果摘要。禁止公开包含工作区画面的日志。

## 4　X1 适配接口

```python
from robot import X1Robot
r = X1Robot()                     # 默认只预览
print(r.to_world('head', (90, 58)).xyz)  # 该像素的表面位置，单位米
r.refresh()                       # 场景变化后，静止时重新取图
print(r.state().left)
print(r.goto('left', by=(0, .01, 0), dry_run=True).request)
print(r.gripper('left', 'open').request)
```

| 方法 | 当前实现 |
|---|---|
| image / look / camera | head、left_wrist、right_wrist，原始 RGB 数组、网格、标点、裁剪和拼图。当前预览 448×252。 |
| find / measure | at 像素种子连通区域。measure 给出表面点，未提供语义分割、物体完整尺寸或抓取角。 |
| to_world / to_pixel | 默认按头摄像素查同帧深度，反投影到世界系。显式传 z 仍可求已知平面交点。腕摄只提供 RGB 观察。 |
| goto | xyz 或 by，pitch、yaw、roll 单位为度。auto 和 line 均用 KSystem 直线规划、arm_only、settled。dry_run 仅构造请求，不做 IK 可达性验证。 |
| gripper / home | open、close 或 0..1 对应 100、0 或百分比，物理开口宽度未知。home 只恢复本轮起始末端位姿，不改变夹爪，不能代替整机 Home。 |

`robot.py` 的显式 live 模式复用本地 KSystem WebSocket，动作入口与推理脚本分离。已收到真机运动和夹爪回执。执行后重新 refresh 获取图像。本地循环使用 X1 专用工具集，与官方仿真 Python 执行环境有差异。

**坐标定义**　世界系原点取 base_link 原点，轴向为右、前、上。世界 (x,y,z) 对应 base_link (y,−x,z)，单位米，未把桌高设为 0。姿态使用 Rz(90°+yaw) Ry(pitch) Rx(roll)。依据手板 3 URDF，把模型抓取系的 +X、+Y 对应到 EE 的 +Z、+Y，暂用 KSystem 标称 EE 点。未叠加仿真机器人的工具偏移，实际指垫中心仍待实测。

```text
T_armBase_EE = inv(T_base_armBase) · T_base_world · T_world_grasp · inv(T_EE_grasp)
```

**实测记录**　[同帧无网格](../../work/riemann-rua/trial1/location.png)落在桌面。[网格版](../../work/riemann-rua/trial_grid/location.png)点中红色物体。[新一轮 RGB-D](../../work/riemann-rua/trial_depth/location.png)再次点中，三轮推理分别为 4.43、9.98、8.21 秒。模型种子 (92,52)，连通区域中心约 (90.26,58.12)，[表面点估计](../../work/riemann-rua/trial_depth/surface.json)约为世界系 (−435,251,781) mm。该点不代表抓取位姿。

**定位限制**　若目标被遮挡或像素深度无效，需重新取图或换点，不自动切到三角测量。

**历史对照**　camera311.json 与两块相机板当前内外参逐项核对，头摄正运动学对上三份历史 KSystem 相机位姿。头摄 (90,59) 与右腕 (161,148) 的同物体视线相距约 56 mm。视角、选点、手眼标定和异步采样均可能影响结果，不能据此判定某一相机偏差为 56 mm。三路图与关节反馈没有硬件同步。下一步用静止的多个标记点验证手眼外参和实际 TCP，再做空载试动。
