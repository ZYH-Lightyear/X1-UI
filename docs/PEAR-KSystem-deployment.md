# PEAR 接入 X1 / KSystem：调研与部署方案

核对日期：2026-12-10。项目为 MIT Han Lab 的 [mit-han-lab/pear](https://github.com/mit-han-lab/pear)。源码核对版本：`dfcd661046bc4407b98760c41b2fc4356484fbed`。

本文保留初次部署调研与接口审计。后续已完成[最小接入工具与交接文档](../integration/x1_pear/README.md)：状态、三路 RGB-D 采集及离线投影已在真机验证，动作适配和模型入口已有实现及离线测试；真实模型调用和运动闭环尚未验证。没有在机器人上安装 PEAR、启动任务或发送运动指令，GPU 尚未选定。下面“还需完成”的条目保留初次设计背景，最新完成度以交接文档第 8 节为准。

**最新约定：用户已允许 PEAR 自动循环，以及 KSystem IK 带动躯干。IK 和运动规划复用 KSystem，不引入 cuRobo 或 YAM 的 IK。本文调研仍不启动真实任务；后续具体任务启动后无需逐动作确认。**

## 1. 能不能跑

可以进行适配，当前不是直接安装后即可使用。官方真机后端只有双臂 YAM 和单臂 SO-101，没有 X1/HB200/KSystem。先使用发布的 PEAR 模型做推理，不需要先搭建强化学习训练集群。

模型每轮接收图像和机器人状态，输出末端位姿增量与夹爪动作；执行结束后，再观察并生成下一步。首个任务建议为桌面抓放，允许 KSystem 根据目标协调手臂与躯干；底盘导航是另一个接口范围，需要任务明确涉及后再接入。

作者报告在 YAM 的 30 次真实任务试验中完成 18 次。该结果支持尝试迁移，不能推导出 X1 的成功率或可靠性。[项目实验](https://mit-han-lab.github.io/pear-blog/)

## 2. 建议部署结构

```text
GPU 服务器
  PEAR 模型 + vLLM（OpenAI-compatible API，默认 8000/v1）
                  ↑ 图像、状态、任务 / ↓ 动作建议
同一机器人局域网中的 Linux 工作站
  PEAR 自动推理循环 + KSystem 适配器
       ├── 8989：KSystem App，发现并读取相机 JPEG 服务
       └── 8990/manipulation/v1：状态、运动请求、执行结果
机器人 192.168.88.30
  现有 KSystem App + 独立 Manipulation → 现有电机控制
```

Linux 工作站可以与 GPU 服务器是同一台机器。采用远程 GPU 时，局域网工作站仍负责状态检查、执行结果及失联处理。模型不需要持有机器人 Token。

继续保留原版 KSystem Host 作为监控和人工调试界面。PEAR 提供高层末端动作，KSystem 保留底层控制与规划职责。App 的远程 Brain、行为树、Host 人工控制和 PEAR 不应同时竞争动作资源；服务可以共存，动作写入必须协调。

## 3. GPU 与需要安装、下载的内容

当前官方单卡部署配方：

| GPU | 官方权重方式 | 对本项目的意义 |
|---|---|---|
| RTX 5090，32 GB | NVFP4，FP8 KV cache，并将部分组件放在主机内存 | 已有明确配方，可作为单机器人初期实验候选；需评估主机内存和上下文长度 |
| RTX PRO 6000，96 GB | NVFP4，BF16 或 FP8 KV cache | 显存余量更大，适合较长上下文；这里指官方配方对应的 Blackwell 卡 |
| GB300 | NVFP4 或 BF16 | 有官方配方，有现成资源再考虑 |
| H100/H200/H20、L20、4090 等 | 上述 deploy 目录未提供对应单卡配方 | 不能直接把 GPU 名字替换进去；需另核对精度、显存、内核和 vLLM 支持 |

H100/H200 出现在仓库总体硬件支持中，不等于每个部署脚本都支持它们。现有设备若不在单卡配方内，先验证兼容性，不急着购买新卡。[部署说明](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/examples/models/qwen3_8_27b_pear/deploy/README.md)

需要准备：

- 固定版本的 PEAR 源码。
- 最终模型 [Qwen3.8-27B-PEAR](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR)，或官方支持 GPU 上的 [NVFP4 版本](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-NVFP4)。先用经过 LIBERO + RoboDojo 训练的最终模型，不选 LIBERO_only 消融版本。
- 官方加速配方要求的 [Qwen3.8-27B-PEAR-DFlash2](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-DFlash2) draft 模型。
- 独立的模型服务环境和 Station/适配器环境，不装进现有机器人控制器环境。

本次源码版本的服务安装器锁定 Python 3.12.15、CUDA 13.0 构建、vLLM 0.28.0、PyTorch 2.13.0 等依赖。应使用同一提交下的安装器与锁定文件，安装前检查 GPU 主机驱动兼容性；这里没有现场验证任何 GPU 驱动。[版本](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/scripts/install/versions.env)、[服务依赖](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/scripts/install/server/constraints.in)

官方 Station 不要求 GPU，但安装器还会安装 YAM SDK、RealSense、LeRobot 等依赖。先放在独立 Linux 环境验证；KSystem 专用最小依赖集尚需拆分，不能声称在机器人 ARM 系统或当前 Mac 上已可直接运行。

**注意下载对象：** `scripts/download_model.sh` 默认下载的是基础模型 `Qwen/Qwen3.8-27B`，不是 PEAR 最终权重。运行 PEAR 要显式选择上面的 PEAR 仓库，并记录下载 revision。[下载脚本](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/scripts/download_model.sh)

GPU 确定后，在独立 Linux GPU 机器上的安装/启动模板如下。这里只是参考，尚未执行；模型目录需先通过 Hugging Face 下载准备好。

```bash
git clone https://github.com/mit-han-lab/pear.git
cd pear
git checkout dfcd661046bc4407b98760c41b2fc4356484fbed
export WORK_DIR=/data/pear-work
bash scripts/install.sh server

# 仅以 RTX 5090 的官方配方为例；这两个目录必须已包含对应模型。
export GPU=rtx5090
export MODEL=/data/models/Qwen3.8-27B-PEAR-NVFP4
export DRAFT=/data/models/Qwen3.8-27B-PEAR-DFlash2
export RUN=/data/pear-work/runs/server
bash examples/models/qwen3_8_27b_pear/deploy/run_server.sh
```

服务默认提供 `http://<GPU主机>:8000/v1`，模型名 `qwen3_8_27b`。先验证一轮图像推理能正常结束并输出合法动作；模型服务起来不等于机器人适配成功。远程服务使用受控网络或隧道，不直接公开一个可任意访问的推理入口。

不需要为了首次部署安装 LIBERO/RoboDojo/Isaac Sim 或训练用 Ray 集群。以后若要验证仿真迁移或继续训练，再单独搭建。

## 4. KSystem 适配器具体要做什么

### 4.1 读取观察

- `8990` 原生 WebSocket 二进制 MessagePack：Token 握手、`server_boot_id`、请求编号、查询/订阅、重连和结果处理。
- 读取 `get_status`、`get_robot_info` 中的关节、末端位姿、夹爪状态、数据有效性和故障状态。不能用上一条命令的目标当成实际观测。
- 通过 App 的服务发现查找 `/jpeg` 结尾的相机服务，解码 JPEG，保留 `camera_id`、`frame_id`、`timestamp_ns` 等信息。已实测头摄可读；左右手摄当前返回 `transport_error`，见第 8 节。
- 相机与状态要有新鲜度检查；跨机器不能直接比较各自的 monotonic 时间，需定义接收时间和采样时间的含义。

参考：[本机使用说明](../README.md)、[原生协议快照](../work/ksystem-protocol-schema.txt)、[Host 相机实现](../work/official/ksystem-host/src/components/panels/CameraViewPanel.vue)。

### 4.2 坐标、单位与工具中心

PEAR YAM 格式是末端**增量**：XYZ 单位厘米，姿态为固定轴 XYZ 的 roll/pitch/yaw，单位弧度。KSystem 接口使用米和四元数；Host 遥测显示约定为 XYZW，动作端也需用当前协议和离线样例交叉核对。

不能仅把厘米除以 100：还要确定 PEAR 工作坐标系到 KSystem `base_link` 的变换，以及 PEAR 工具坐标系到 X1 实际 TCP 的固定变换。YAM 的双臂基座间距、夹爪朝向和相机提示词不能沿用到 X1。

建议明确以下流程：

1. 由当前测量得到工具在工作坐标系中的位置和固定轴 XYZ RPY。
2. 位置加上 `delta_cm / 100`；RPY 按 PEAR 定义逐分量加增量，再转回旋转矩阵。
3. 应用工作坐标系、机器人基座和 TCP 的变换，形成 KSystem 绝对目标。
4. 转成正确顺序的单位四元数；处理角度分支和奇异姿态。

RPY 相加不等价于任意顺序的四元数增量相乘。X1 每臂 7 关节与 YAM 的 6 关节不同，但末端动作格式允许保留；逆解、冗余姿态与关节限制由 KSystem 处理。

来源：[动作类型](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/pear/deploy/station/control/robots/yam/motion/actions.py)、[坐标换算实现](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/pear/deploy/station/control/robots/yam/motion/kinematics.py)。

### 4.3 动作映射和结果

| PEAR 侧语义 | KSystem 侧候选接口 | 还需完成 |
|---|---|---|
| 一只手的末端增量 | 换算为 `XquatMoveReq` 绝对目标 | 坐标、TCP、逆解范围、速度、限位 |
| 双手同一轮动作 | `DualXquatMoveReq` | 一次协调规划，验证整条路径；不拆成两条抢占指令 |
| 夹爪开/关/保持 | `SetGripperReq` | 本机开闭角、方向、电流与超时；不能复制 YAM 参数 |
| 动作完成与新状态 | 动作结果 + 最新遥测 | 区分已接收、完成、到位、稳定、抓住物体 |
| 停止或取消 | 本机相应取消/保持接口 | 核对作用范围及保持语义，另行验证；关闭连接不算停止 |

YAM 当前部署代码把 `width > 0` 当作打开、`width < 0` 当作关闭、`0` 保持，并不是按输出数值移动多少厘米。其默认执行顺序为先手臂、后夹爪。应明确继承或更改这些语义，并将真实结果反馈给模型；不能把“闭合成功”直接报告成“已抓住”。[动作规划](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/pear/deploy/station/control/robots/yam/motion/planning.py)、[执行顺序](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/pear/deploy/station/control/motion/execution.py)

### 4.4 复用 KSystem 的全身 IK 与运动规划

Host 的 `XquatMoveReq` 示例明确写出：`ik_domain: auto` 会先固定躯干/支撑臂，必要时启用全身辅助。用户已明确允许躯干辅助，因此保留 KSystem 的全身协调能力；适配器负责坐标、单位、TCP、状态及结果转换，不另做 cuRobo 或 YAM 逆解。仍需核对当前 IK domain、速度、碰撞/稳定性约束与动作资源范围。

模型输出仍是末端目标；由 KSystem 选择手臂和躯干的关节运动。任务的执行范围应由控制器约束；默认 `execution_policy: replace` 也不能直接复制到可能存在其他任务的现场。

参考：[Host 动作目录](../work/official/ksystem-host/src/features/manipulation/controlCatalog.ts)、[请求字段快照](../work/ksystem-protocol-schema.txt)。

## 5. 为什么不是写一个 YAML 就结束

PEAR 通过 `robot_class` 加载机器人，但当前 `BaseRobot` 内部依赖 `JointControlLoop`、关节驱动、规划与保持状态；`open()` 会打开控制循环并使能手臂。YAM 后端不是一个只发网络请求的通用接口。

建议分两步开发：

1. **最小闭环：** 复用 PEAR 的模型客户端、提示词结构、观测组织和动作解析，单独写 KSystem 网络客户端及“观察—推理—执行—反馈”自动循环。第一版不必接入原版 Station 的全部 GUI。
2. **完整 Station：** 再增加 KSystem 后端，抽象网络控制器的观察、执行、等待、取消、故障及生命周期接口，适配 GUI。不能只继承 YAMRobot 改 IP；也不应把 KSystem 网络查询伪装成直接硬件的高频关节驱动。

`open/close` 对 KSystem 应定义为客户端连接/断开，不自动启停控制器或电机。原版 Home、Enable、Disable 按钮必须审查映射；PEAR Home 不能直接等同于这台机器的全身 home。

来源：[BaseRobot](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/pear/deploy/station/control/robot.py)、[AgentLoop](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/pear/deploy/station/agent_loop/agent_loop.py)。

## 6. 逐步落地和验收

| 阶段 | 做什么 | 通过条件 | 是否运动 |
|---|---|---|---|
| A：观察 | 读取状态与相机，记录实际坐标/相机角色 | 图像更新、状态有效、时间与单位明确 | 否 |
| B：离线推理 | 把静态图/状态交给 PEAR，解析动作 | 输出合法，单位转换和目标可视化正确；不连接动作发送器 | 否 |
| C：只生成建议 | 使用实时观察，生成候选动作并记录 | 超时、断线、坏格式均无动作发送；不能虚构“执行成功”推进任务 | 否 |
| D：执行器验证 | 先验证明确目标和夹爪，再验证手臂/躯干协调 | 方向、TCP、约束、到位及停止均验证 | 会运动，任务启动时说明范围 |
| E：自动抓放 | 一个轻软物体和明确区域，允许躯干辅助 | 自动循环，记录每步真实成功/失败，保留人工停止入口 | 会运动，允许自动循环 |
| F：双臂或更长任务 | 增加视角和双臂协调，明确故障恢复 | 前述闭环稳定后再扩大任务范围 | 会运动 |

原版 `AgentLoop._dispatch()` 收到模型动作后直接调用 `robot.execute()`。按用户最新约定保留自动循环，不增加逐动作人工确认门。每轮仍须检查观察新鲜度、控制器启动实例、当前任务归属和目标有效性；动作完成或失败后将真实结果传回模型。

连接失败、反馈过期、模型超时、控制器重启或观察已改变时，不自动重放动作。已提交动作的取消/保持策略必须单独验证，不能假设杀死 Station 或断开 WebSocket 就能停止机器人。

## 7. 目前的缺口与不必先做的事

已具备：KSystem 的原生状态与末端动作接口、Host、机器人模型和本机部署记录。

仍需核验/实现：手摄 SDK 数据的网络接入（或恢复 KSystem 手摄 RPC）、TCP/坐标变换的物理精度与动态时序、夹爪端点和反馈、IK 执行范围、动作结果及停止语义、网络适配器、自动循环与停止机制、GPU 服务兼容性。手板 SDK 取图已在第 9 节验证；尚未证明 PEAR 能在这台 X1 上完成抓放。

先前 Table Setup 提示缺少桌面网格 YAML；这影响 KSystem 自带的相关桌面技能，但**不是 PEAR 读取 RGB 和输出末端动作的必需条件**。深度和网格可以辅助边界校验，却不需要为了测试 PEAR 先把整套行为树接通。无论是否使用网格，仍要测量实际桌面与工作空间。

同样，先不重训模型、不更换 KSystem 控制器、不刷固件，也不照抄 YAM 的电机标定、Home 或摩擦扫描命令。优先完成 A—C，确定数据、坐标和模型输出正确，再启动明确范围的真实执行验证与自动循环。

## 8. 头摄、手摄、深度与 pixel_to_3d 实测

2026-12-10 约 20:02（北京时间），只读调用现有 App。App PID 7893、Manipulation PID 3193 仍在监听，相机服务 active。未启停任何机器人服务。

| 数据 | 入口 | 本次结果 |
|---|---|---|
| 头摄单目 RGB | `perception_main/jpeg` | 1280×720 JPEG 成功，连续请求帧号增加，标定随帧返回 |
| 头摄双目 RGB | `perception_main/stereo_jpeg` | 左/右 JPEG 均成功，camera ID 0/1 |
| 左手摄 RGB | `perception_left/jpeg` / `stereo_jpeg` | `transport_error` |
| 右手摄 RGB | `perception_right/jpeg` / `stereo_jpeg` | `transport_error` |
| 头摄深度 | `perception_main/depth_frame` | 640×352，901120 字节，对应 float32 米单位深度；还返回双目 NV12、标定和运动学快照 |
| 手摄深度 | `perception_left/depth_frame`、`perception_right/depth_frame` | `transport_error`，接口注册不代表实际深度可用 |
| 头摄同步几何 | `frame_context/capture_synced_raw_frame` | 成功返回图像、深度、内参、camera-to-base 变换及机器人状态 |

手摄故障定位：头板配置把 `perception_left/right` 转发到 `tcp://172.20.0.2:10001`。日志持续报告连接超时；本次 TCP 探测手板 `22` 端口成功、`10001` 端口拒绝连接。因此手板主机在线，当前 RPC 链路不通。随后按手册通过 `ssh handcam` 登录，确认 Camera Service 正常、KSystem App 未运行，并直接用 SDK 读到了两组图像与深度，详见第 9 节。未启动手板 App；手眼标定精度仍需另验。

### PEAR 本身是否需要深度

官方 YAM 真机实现只启用 RealSense 的 `rs.stream.color`；观测消息将 uint8 RGB 编码为 JPEG，并与末端状态交给模型。**原始 PEAR 推理路径不要求深度，也没有必须调用的 pixel_to_3d 工具。** 机器人现有深度可用于我们自己的几何检查、工作空间约束或额外感知工具；若让模型调用该工具，需要扩展推理循环，属于对原实现的增强。

源码：[相机读取](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/pear/deploy/station/control/robots/yam/hardware/cameras.py)、[模型观测消息](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/pear/deploy/station/agent_loop/messages.py)。

### pixel_to_3d 的实现依据

本次没有发现名为 `pixel_to_3d` 的已注册 RPC，但现有同步接口提供了完成计算所需的数据。只读请求为：

```json
{
  "require_types": ["HeadImage", "Depth", "RobotState"],
  "camera_domains": ["Head"],
  "depth_domains": ["Head"],
  "force_head_cam_extrinsic_in_base_link": true
}
```

最后一个字段要求返回 base_link 下的头摄外参，不是移动头部的命令。先把目标像素对应到已对齐深度图，再按对应分辨率的内参计算：

```text
Z = depth[v, u]                  # 米，光轴方向深度
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
p_base = R_base_camera @ [X, Y, Z] + t_base_camera
```

本次根据部署代码的缩放约定，对同一同步帧的深度像素 `(320,176)` 做了纯数值验证：深度约 0.409 m，相机坐标约 `(0.00586,0.00014,0.409)` m，base_link 坐标约 `(0.25249,0.02657,0.81489)` m。该点只是采样示例，不是物体抓取目标，也不是经外部测量验证的定位精度。

实现时必须处理：

- RGB 为 1280×720、深度为 640×352，不能用相同下标直接索引。以实际缩放/裁剪/校正配置换算像素和内参，核对像素中心约定。模型看过的裁剪/缩放图也要保存反变换。
- 图像、深度与几何使用同一次采集；此次 camera/depth 时间戳一致，head calibration 与机器人状态的 sample 时间戳一致。
- 相机使用 Unix 时间戳，机器人状态含启动后单调时间；返回的 `source_sync_max_error_secs` 因时钟混用出现约 1.8e9 秒的异常值。不能据此声称真实延迟几十年，也不能只凭 `complete=true` 宣称运动中的对齐已验证。需要按采集键、传感器序号及已核实的时钟映射处理。
- 躯干和头部可以动，camera-to-base 变换必须随帧更新；不能把当前外参当成固定安装变换复用。
- 深度零值、非有限值、物体边缘、反光/透明区域需要拒绝或采用有依据的邻域估计。样例深度数组数值有效不等于每个像素的测距都准确。

原始核验记录：[audit.json](../work/pear-camera-audit/audit.json)。只读探测代码：[probe.py](../work/pear-camera-audit/probe.py)，包含相机服务白名单，输出仅保存二进制摘要、标定和示例坐标；没有动作发送接口。

## 9. 手册给出的手摄直读方法：已验证

依据 [HB200 使用手册](../HB200手板2样机使用文档说明.pdf) 第 2 页（SSH 跳转）、第 5—9 页（相机服务与资源）、第 22—23 页（Python 示例）。手板的系统 Camera Service 独立运行，SDK 按需申请相机资源，**取手摄数据不要求启动 KSystem App**。

2026-12-10 约 20:06 实测：

- 从头板执行 `ssh handcam` 成功，主机为 `robot-106-handcam`。该别名使用既有身份文件；直接 `ssh root@172.20.0.2` 不会自动选中同一身份。
- `camera-service.service` active；`camera_service` 与 `camera_stream_gateway` 已运行，未发现运行中的 KSystem App。
- `/userdata/ksystem/current/configs/board/runtime.toml` 明确将 `left_hand` 映射到 Camera Service pair 1，`right_hand` 映射到 pair 0。
- 每组读取 20 个不同 CaptureKey，均取得 1280×720 左/右 NV12 和 640×352 U16 深度；图像、深度 CaptureKey 一致，订阅已经释放。
- 刚启动的首帧有约 27—29 ms 双目时间差，后续明显降低。因此正式接入应预热并检查同步，而不是使用第一帧即开始定位。本次不是长期稳定性或测距精度验收。

| 机器人侧 | 手板本地 pair_id | 该双目对的左/右 camera_id |
|---|---|---|
| 右手 | 0 | 1 / 0 |
| 左手 | 1 | 3 / 2 |

`--side left/right` 指一组双目的左目/右目，不是机器人的左手/右手。`pair_id` 是板内编号，不是跨板全局 camera ID。

从电脑进入手板：

```bash
ssh root@192.168.88.30
ssh handcam
```

手板上读取右手图像和深度，命令会打印数据尺寸与帧信息，随后释放订阅：

```bash
python3 /usr/app/share/samples/camera_gst_client/python/python_api_example.py read \
  --pair-id 0 --resource nv12-full --resource depth --timeout 12
```

左手使用同一命令，把 `--pair-id 0` 改为 `--pair-id 1`。需要保存 JPEG 时，可使用手册的拍照工具；以下保存命令已核对本机 `--help`，本轮未执行：

```bash
# 在手板执行，分别保存右手、左手的双目照片。
/usr/app/bin/camera_capture --pair 0 --side both --resolution 1280x720 --formats jpeg
/usr/app/bin/camera_capture --pair 1 --side both --resolution 1280x720 --formats jpeg
```

手板当前 pipeline 的照片目录为 `/userdata/camera/images`。手册还有 `camera_visualizer` 的 9003 Web 预览方式；可执行文件存在，但本轮未启动。正在运行的 `camera_stream_gateway` 使用 8080，两者不是同一个服务。

PEAR 连续取图可以在手板使用 `CameraDataClient().subscribe_bundle(...)`，循环 `read_latest()`，把 NV12 转成 RGB/JPEG 后送给外部 Station。该 SDK 用本机共享内存/UDS，不能让 Mac 或 GPU 主机直接导入模块就读取手板内存；仍需一个网络传输层，或恢复 KSystem App 后走现有 JPEG RPC。按 CaptureKey 去重，复制需保留的数据后 `frame.release()`，结束时关闭 reader。手板 SDK 深度是 U16 毫米，与 KSystem RPC 的 float32 米格式不同。

核验记录：[hand-sdk-audit.json](../work/pear-camera-audit/hand-sdk-audit.json)。此次只申请相机与深度资源，没有启动 KSystem App、重启控制器或发送运动指令。
