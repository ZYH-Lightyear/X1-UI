# X1 手板 3 · MuJoCo 桌面验证

[旧版四视角回放](runs/sim-check-20261225-112444-852070/replay.mp4) · [本地脚本日志](runs/sim-check-20261225-115135-095683/events.jsonl) · [H20 脚本日志](runs/sim-h20-check-20261225-114431-151642/events.jsonl)

![场景](runs/sim-h20-check-20261225-114431-151642/initial/overview.png)

默认开发路径见 [H20 独立仿真与 Policy](H20.md)。下文的 8789 是本机回放服务，18789 是 H20 回放服务。

## 浏览器仿真台

在本目录运行 `.venv/bin/python web_server.py` 后打开 [127.0.0.1:8789](http://127.0.0.1:8789/)。页面只读，无真机控制入口。默认展示 H20 红叠蓝脚本回放。可旋转、缩放、切换视角，点击相机快照放大。时间轴按 20 Hz 采样，快照在动作结束时更新。勾选“跟随新任务”后，运行新的 run.py 仿真实验会自动切换到该任务，逐步显示最新状态。手动选择历史记录会暂停自动跟随。浏览器渲染使用 work/official/ksystem-host/node_modules/three。

| 相机快照 | 内容 |
|---|---|
| 原图（默认） | 三路 1280×720，不补边、不裁切。缺失原图的旧任务只展示去补边的历史帧，并标记 640×360。抓取特写是额外观察视角。 |
| RUA 画幅 | 与手板 3 复用同一导出函数，16:9 画面上下各补 60 px 到 640×480。 |
| 模型实收 | 按轮展示推理 HTTP 请求里的全部图片，保留历史帧、工具裁图、重复图和顺序。只在模型运行有请求记录时可用，未展开 vLLM 内部张量。 |

## 本机直接运行

当前 Mac 已装好环境。先打开 Docker Desktop。只看场景或回放无需 Docker。

```bash
cd /Users/zyh/knowin/x1/integration/x1_mujoco
.venv/bin/mjpython view.py
.venv/bin/python run.py check
```

| 命令 | 作用 |
|---|---|
| `.venv/bin/python run.py scene` | 输出初始视角、标定、深度和状态 |
| `.venv/bin/python run.py check` | 本机官方 Kernel 执行 [stack.kernel](stack.kernel)，用固定像素和实时仿真深度抓红块叠到蓝块上，不调模型 |
| `.venv/bin/python run.py check --script right.kernel` | 自定义官方工具脚本，示例让右侧 TCP 上抬 20 mm |
| `.venv/bin/python run.py h20-check` | 同一堆叠脚本走 H20 的官方 Kernel，验证双向传输 |
| `.venv/bin/python run.py model "Stack the red block on the blue block."` | H20 已部署的 Riemann-RUA-27B 自主推理，动作只进入本地 MuJoCo |
| `.venv/bin/mjpython view.py runs/sim-check-20261225-112444-852070` | 可旋转的三维循环回放 |
| `.venv/bin/python replay.py runs/sim-check-20261225-112444-852070` | 用 FFmpeg 导出 20 fps、1280×720 的四视角视频 |

每次运行打印本地目录。每步保存三路 RGB、头摄深度、相机矩阵、末端和夹爪读数。raw/ 存传感器原图和 sensors.json，goto 另存 packet.json、request.json 和 plan.json。qpos.npy 每 50 ms 记录一次全场状态。回放按仿真时间，省略推理和网络等待。自定义任务的 stacked 字段只衡量红叠蓝。

## 接入和坐标

- [scene.py](scene.py) 从 Host 的 HB200s_v3_26w42_3d URDF 转换出 [scene.xml](build/scene.xml)。初始关节取自手板 3 第 151 条归档快照，两爪开度分别约 99.96% 和 0.98%。请用 view.py 加载该姿态。桌面顶高 0.760 m，沿基座 Y 长 2 m，沿 X 宽 1 m，近沿 X=0.15 m。红蓝块暂定边长 40 mm、质量 40 g。改 BLOCKS 后执行 `.venv/bin/python scene.py`，固定像素脚本需一起更新。
- [world.py](world.py) 复用 X1 的坐标和 TCP 定义。RUA 的 (x,y,z) 对应基座的 (−Y,X,Z)，高度始终是绝对值。[相机标定](../x1_riemann/camera311.json)取自 robot-311-hq 的校正图像。逐路设置 fx、fy、cx、cy 和光心偏移，头摄跟随躯干和颈部，腕摄跟随各自 EE。头摄经 JPEG 解码，双腕经面积缩放和 JPEG 80，得到 448×252。随后共用 [观测导出](../x1_riemann/x1_observation.py)。
- 头摄按[实际数据包](depth311.json)的内参单独渲染 640×352 光轴 Z，保存 uint16 毫米，0 表示无效。to_world 用相同有效区域和像素中心映射做最近邻采样，双腕仅 RGB。
- 头摄 RGB 和深度共用 [camera_options](scene.py)，渲染时隐藏镜头外壳 b_link1。可视组 1 专用于该外壳。腕摄、全景、特写和物理碰撞保留它。历史任务的快照和模型请求图像保持原样。
- [run.py](run.py) 复用 x1_riemann 的观测导出和工具分发。H20 模式通过 huoshanyun_h20 使用 Riemann-RUA/runs/x1 下已有适配器和官方 HarnessEpisode，模型端口 18380。Mac 只实例化 X1Sim，无真机切换开关。支持 look、state、to_world、goto、gripper、wait 等。接触失败或不可达会回传现有适配器的结果，原始 KSystem 报告留在本地。
- [plan.cpp](plan.cpp) 调用手板 3 归档的 KSystem Pure Planning。每个 goto 从仿真关节状态重新规划，提取 2 ms 间隔的七关节参考轨迹。固定躯干和非活动臂，使用归档自碰撞设置，未接入实时环境地图。规划容器禁网，未接硬件。

## 实测与边界

本机运行 `.venv/bin/python verify_alignment.py`。校验了 10 份真机深度包、导出的 K 和有效区域、MuJoCo 实际投影和外参。四路投影内参最大差约 0.00005 px，0.76 m 仿真桌面局部反投影高度误差中位数 0.21 mm，最大 0.43 mm。该结果仅衡量仿真内部一致性。

第 151–159 条归档逐条恢复起始关节、速度、加速度、双爪、五维躯干/颈部和独立 q_ref。按派发记录反算当时的 arm_base_link，再用规划快照计算规划基座。保留实际生效的 fast_planning=true，日志原始字段为 false。原始 yaw=0° 的 9 条均在 endpoint_ik 报 target_unreachable，只改 yaw=180° 的 9 条均得到轨迹，见[对照日志](build/verification.log)。没有在适配器里修改模型姿态。可用 `--start-action 151` 至 `159` 指定第一步的历史状态。常规实验使用同一时刻的派发和规划坐标，后续从仿真更新状态，按静止边界取零速度、零加速度。

本机拆进程后，固定脚本红叠蓝中心水平偏差 2.49 mm。Mac 仿真配 H20 Kernel 时约 2.51 mm，高差 39.99 mm。判定要求红蓝接触、蓝块接桌面、红块高于蓝块且已脱离夹爪。

[27B 独立试跑](runs/sim-model-20261225-112526-253734/events.jsonl) 已完成取图、推理、两次 goto、闭爪和新图回传。指令要求仅抬左手 20 mm，模型却向蓝块附近下降并空夹，已人工结束。脚本成功不能当作模型成绩。

机械臂按参考位置回放，不模拟伺服跟踪误差或柔顺受力。夹爪使用位置驱动、URDF 联动和摩擦接触，积木为自由刚体，无吸附。抓持状态由两指同时接触同一块估计。摩擦、夹力、简化网格凸包、相机噪声和延迟未对真机标定。Mac OpenGL 会提示深度精度受限，当前仅验证了桌面附近的取点。仿真只在动作和 wait 时推进。

## 重建

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scene.py
./plan.sh build
```

依赖本工作区的 work/official/ksystem-host、work/riemann-rua/repo、integration/x1_riemann、integration/x1_skydive 和 [离线规划归档](../../work/diagnostics/rua-red-blue-225227/README.md)。plan.sh 使用本机已有的 Linux ARM64 开发镜像。C++ 读取轨迹依赖 0.3.0-f4e7 的二进制布局，升级库时需要重新核对。不要清理该归档的 offline 目录。
