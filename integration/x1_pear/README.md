# X1 / KSystem 接入工具与交接说明

更新：2026-12-10。对象：`192.168.88.30`，HB200 profile，原版 KSystem App + 独立 Manipulation。先读本页即可完成状态查询、相机采集和模型单轮预览。原版网页操作及服务启动见[项目使用说明](../../README.md)；PEAR 原理见[方法与提示词说明](../../docs/PEAR-method-and-prompts.md)。

**交付状态：相机、深度、状态读取已在真机验证；动作转换、协议处理及模型请求经过离线测试。真实模型调用、夹爪标定、这套适配器的运动及抓放闭环尚未验证。准备过程中没有发送运动、夹爪、使能、Home、取消或服务重启指令。**

用户已允许任务启动后的自动循环和躯干辅助。任务范围确定后，使用 `run --execute` 启动，不逐动作询问；普通 `capture`、`infer`、`plan` 和不带 `--execute` 的 `run` 都不会发送动作。

## 1. 接入结构与入口

```text
工作站 Python（Mac 或 Linux）
  ├─ SSH → 头部板 192.168.88.30
  │         ├─ App 8989 → 头摄 RGB-D 与同步几何
  │         ├─ Manipulation 8990 → 状态 / IK / 运动规划 / 执行
  │         └─ ssh handcam → 手部板 172.20.0.2 → camera_gst SDK
  └─ 模型 API：OpenAI Responses 或 PEAR vLLM
```

| 接入项 | 地址 / 实现 | 已验证范围 |
|---|---|---|
| 原版 Host | `http://192.168.20.212:28888/ksystem-host/` | 网页可达，已有人工操作记录 |
| App | `ws://192.168.88.30:8989/` | 头摄同步 RGB-D RPC |
| Manipulation | `ws://192.168.88.30:8990/manipulation/v1` | Token 握手、状态和机器人信息 |
| 头摄 | `frame_context/capture_synced_raw_frame` | 1280×720 RGB、640×352 深度、头部几何 |
| 右手摄 | 手部 SDK `pair_id=0` | 同一 capture 的 RGB、深度输入图、深度 |
| 左手摄 | 手部 SDK `pair_id=1` | 同上 |
| GPT-6 Astra | `https://api.openai.com/v1/responses` | 请求构造与返回解析 mock 测试；未调用账户 API |
| PEAR | `http://<GPU主机>:8000/v1/chat/completions` | 请求构造与返回解析 mock 测试；模型未部署 |

手摄 RPC 转发当前失败，但原生 SDK 可用。本工具通过头部板已有的 `handcam` SSH 别名访问手部板，不需要启动手部 KSystem App。`handcam` 使用机器已有身份文件；不要复制私钥到模型服务器。

## 2. 环境与登录

工作站需要 Python 3.9+、OpenSSH。`x1.py` 只用标准库，不需要 PyTorch、cuRobo、PEAR Station、ROS 或 OpenAI Python SDK。只有离线 `pixel_to_3d.py` 需要 NumPy。机器人两块板上现有的 Python、NumPy、OpenCV 4.5.4、`/usr/app/python/camera_gst` 已验证可用，不需要本次重新安装。

在项目根目录运行：

```bash
cd /Users/zyh/knowin/x1
python3 integration/x1_pear/x1.py --help

# 交互登录一次，建立本机 SSH 复用连接；使用自己的现有登录凭据。
ssh -MNf -o ControlMaster=yes -o ControlPersist=8h \
  -o ControlPath=/tmp/x1-pear-ssh root@192.168.88.30
export X1_SSH_SOCKET=/tmp/x1-pear-ssh
export X1_SSH_HOST=root@192.168.88.30
```

已有密钥登录时可以不设置 `X1_SSH_SOCKET`。脚本使用 `BatchMode=yes`，不会在后台等待密码。如果沿用本次会话的 master，可暂设 `/private/tmp/x1-ksystem-recheck.sock`；这个路径不是其他电脑的默认配置。

App 密码从机器人 `configs/common/runtime.toml` 读取；Manipulation Token 从 `/userdata/manipulation/token` 读取。二者只在机器人进程内使用，不传给模型、不保存在采集结果中。SSH 凭据、App 密码和 Manipulation Token 互不相同。

先确认服务已经运行。启动恢复步骤在[项目说明第 2 节](../../README.md#2-正常连接流程)。尤其不要把 `manipulation-deploy-session launch` 当成无副作用的健康检查：它会重启控制器。采集工具不会自动启动服务。

## 3. 查询与采集：现在可直接使用

```bash
python3 integration/x1_pear/x1.py status > /tmp/x1-status.json
python3 integration/x1_pear/x1.py capture --out work/my-first-capture
```

每次 `--out` 必须使用新目录，避免旧帧与新结果混在一起。失败目录不算完整采集；只有成功写出 `observation.json` 才完成。

```text
my-first-capture/
  observation.json         # 采集前后真实状态、controller boot ID、本机时间
  head/rgb.jpg             # 头部双目左眼，全分辨率
  head/depth.npy           # float32，米；无效值需检查
  head/meta.json           # 相机参数、几何、同步 RobotState
  left/rgb.jpg             # 左手摄，全分辨率
  left/depth_rgb.jpg       # 与深度匹配的 640×352 图，用于选像素
  left/depth.npy
  left/meta.json
  right/...                # 右手摄，同样结构
```

左右手这里指身体左右；每个双目内部又有左右光学眼。当前输出统一取每对的**左光学眼**，不是把 `side=left` 当成左手。右手 pair 0 的左眼 camera 1，左手 pair 1 的左眼 camera 3。

手摄订阅至少等待 15 个不同 capture，要求双目时间差 ≤2 ms，并核对 RGB、深度输入、深度的来源时间相同。SDK 共享内存数据在释放帧前完成复制和编码，退出时关闭订阅。机器人不写照片、没有新增守护进程或监听端口。

这是逐轮快照桥接：头摄与手部采集并发，左右手依次订阅。**三路之间没有硬件同步保证。** 本次完整采集 11.40 秒；手部深度原始 uint16 毫米已转换成 float32 米。不要把这一实现当作实时视频控制或高速运动中的同步 RGB-D。

真实采集样例：[完整目录](../../work/x1-integration-check-20261210)、[头摄](../../work/x1-integration-check-20261210/head/rgb.jpg)、[左手](../../work/x1-integration-check-20261210/left/rgb.jpg)、[右手](../../work/x1-integration-check-20261210/right/rgb.jpg)。当前头摄主要看到桌沿与机器人下方，手摄能看到桌面与夹爪；视野是否覆盖目标要以实际图片判断，不能凭连通性通过就开始抓取。

## 4. 像素到三维

如果本机没有 NumPy，只在工作站建独立环境：

```bash
python3 -m venv integration/x1_pear/.venv
integration/x1_pear/.venv/bin/pip install numpy
```

示例中的 `python3` 可替换成该 venv 的解释器：

```bash
# u=320,v=176：对应 left/depth_rgb.jpg，而不是 1280×720 的 rgb.jpg。
python3 integration/x1_pear/pixel_to_3d.py work/my-first-capture/left 320 176

# 头摄 base_link 数值投影；仍不是经过外部精度校验的抓取目标。
python3 integration/x1_pear/pixel_to_3d.py work/my-first-capture/head 320 176 --base
```

公式为 `X=(u-cx)Z/fx, Y=(v-cy)Z/fy`。输出相机光学坐标，单位米，轴向右、下、前。无效或越界深度会报错，不补造点。

手摄内参来自同帧 SDK 深度描述，输出网格为 640×352。手摄到机器人 base_link 的动态变换尚未接入，`--base` 会明确失败；需要把正确的手眼外参和同一采样时刻 FK 组合后才能扩展。头摄使用 App 返回的相机到基座变换，并检查头部与 RobotState 的样本关联；其全图到深度的缩放配准沿用部署约定，尚未外部标定验证。不能直接相减 Unix 时间和 monotonic 时间来声称全身同步。

PEAR 的基础模型输入是 RGB 和状态，并不要求把深度图送给它。深度工具用于后续几何接入与验证，本版模型循环未把它当成额外感知工具。

## 5. 暂不部署 PEAR：调用 GPT-6 Astra

官方 API 模型名是 `gpt-6-astra`，支持图像输入和 Responses。需要 API key、对应账户模型权限及 API 计费；不能把 Codex 里选中了 Astra 当成外部程序已有 API 凭据。[模型文档](https://developers.openai.com/api/docs/models/gpt-6-astra)、[API 入门](https://developers.openai.com/api/docs/quickstart)。

```bash
export OPENAI_API_KEY='填你自己的 API key'
export OPENAI_MODEL=gpt-6-astra

# 只把已采集图像与状态发送给模型，保存建议，不发送机器人动作。
python3 integration/x1_pear/x1.py infer \
  --observation-dir work/my-first-capture \
  --provider openai --effort xhigh \
  --task '观察桌面，暂不移动任何部件，输出全零动作。'
```

执行 `infer` 会把三张现场图片、位姿和任务发送到所配置模型服务，并产生 API 费用。使用环境变量或本地凭据管理，不把 key 写进仓库。返回合法后新增 `action.json`、`model-meta.json`（模型名、effort、用量）；不保存模型私有推理。`infer` 允许分析历史采集，它本身不检查旧帧是否适合执行。

本次没有你的 API key，也没有进行真实模型请求。接口 mock 测试不能证明账户可用、模型理解了现场或动作能成功。

## 6. 以后切换为 PEAR

GPU 选择、权重与版本安装见[部署方案](../../docs/PEAR-KSystem-deployment.md#3-gpu-与需要安装下载的内容)。本工具不依赖原版 Station 的电机驱动，也不启动 YAM 后端。

```bash
export PEAR_BASE_URL=http://你的GPU主机:8000/v1
export PEAR_MODEL=qwen3_8_27b
# 有鉴权的服务再设置 PEAR_API_KEY。
python3 integration/x1_pear/x1.py infer \
  --observation-dir work/my-first-capture \
  --provider pear --effort xhigh \
  --task '观察桌面，暂不移动任何部件，输出全零动作。'
```

两种 provider 使用同一个 X1 动作格式和 KSystem 适配器。PEAR 服务调用尚未端到端验证；本版只实现 xhigh 配方。我们保留历史测量状态、动作和结果的文本记录，不保留每轮历史图像和模型推理全文，**因此这是 PEAR 风格的工程适配，不是论文实验协议的逐项复现**。

## 7. 动作转换与自动循环

动作格式详见 [X1 system prompt](prompts/x1-system.md)。先用真实状态离线转换，不发动作：

```bash
python3 integration/x1_pear/x1.py plan \
  --observation work/my-first-capture/observation.json \
  --action work/my-first-capture/action.json \
  --out work/my-first-plan.json
```

映射关系：

| 模型输出 | KSystem 接收 |
|---|---|
| 每臂 XYZ 增量，厘米 | 加到实测 `ee_xquat_in_base`，转换为米 |
| roll/pitch/yaw 增量，弧度 | 固定轴 XYZ Euler 逐分量相加，转 XYZW 四元数 |
| 一臂移动 | `XquatMoveReq` |
| 两臂移动 | 单个 `DualXquatMoveReq`，协调规划 |
| 夹爪 width 正 / 负 / 零 | 标定打开角 / 闭合角 / 不发命令 |
| 躯干协助 | `ik_domain=auto`，由 KSystem 决定，不使用 cuRobo |

统一 `base_link`，`motion_planning=true`，`completion_policy=settled`。`execution_policy=enqueue` 避免主动替换已有目标，同时在发送前拒绝忙碌状态；这不是跨客户端原子锁，**任务期间需要独占动作写入**，Host、Brain、行为树不能同时发动作。空数组按当前协议使用控制器默认参考/权重，不关闭原有碰撞检查。

默认单步平移向量 ≤5 cm，每个 Euler 分量 ≤0.2 rad，线速度 0.02 m/s，角速度 0.15 rad/s。只约束末端目标和步长，不能保证整个身体扫掠空间无碰撞。夹爪采用配置角度端点，不把 PEAR `width=-1` 解释成闭合 1 cm。

### 7.1 现场调试前要补的配置

```bash
cp integration/x1_pear/config.example.json integration/x1_pear/config.local.json
```

用现场测量值填写：

- `workspace_base_m`：`[[xmin,xmax],[ymin,ymax],[zmin,zmax]]`，单位米、base_link 坐标；结合桌高、桌沿、双臂和躯干活动区域确定，不能照搬 YAM。
- `grippers.0/1.open_native`、`close_native`、`max_current`：本机验证过的原生开闭值和电流参数。**2026-12-11 更正：旧名称 `open_rad/close_rad` 及模型状态的 `angle_rad` 错误地暗示了弧度；厂商指南明确说夹爪字段透传原生单位，SOC 示例使用 0–100 开度。现改为 native，状态字段为 `position_native`；旧配置会拒绝加载，必须先核对单位再迁移，不能乘除 π/180。** 配置中的 `gripper_angle_baseline=0.5` 不是开闭端点，未据此猜测。无夹爪动作时可暂留 null；有夹爪动作则整轮预检失败，手臂也不会先动。
- 对齐 KSystem EE 坐标轴与实际夹爪/TCP，检查转动方向；当前适配器以控制器 EE 为动作点，没有虚构指尖 TCP 偏移。

以上是当前缺少的测量数据，不是每个动作的确认开关。首轮运动测试须现场明确任务和范围。本次没有代替操作者填写这些值或启动测试。

### 7.2 模型预览与真实循环命令

```bash
# 采集一次 + 模型推理 + 离线转换，完成即退出。
python3 integration/x1_pear/x1.py run --out work/preview-01 \
  --provider openai --task '观察桌面，输出全零动作。'

# 以下带 --execute，会真实移动：仅在现场调试完成、任务已确定后使用。
python3 integration/x1_pear/x1.py run --out work/task-01 \
  --provider openai --effort xhigh --steps 10 --execute \
  --config integration/x1_pear/config.local.json \
  --task '填写本次明确的桌面任务'
```

真实循环每轮：采集 → 检查传感器序号、时效和静止状态 → 模型建议 → 格式/边界校验 → 再读状态并校验 boot ID 与位姿漂移 → 先手臂后夹爪 → 等待匹配的 action ID 最终结果 → 下一轮。需要动作结果 `status=0`；accepted、连接成功、夹爪接触均不等于任务完成。达到轮数上限、全零动作、模型错误、非法动作、控制错误或结果不确定时退出，不自动重发。

工作目录按 `000/001/...` 保存观察、建议、离线计划及已返回执行结果。错误时保留终端报错。最多 25 轮；单次模型请求 240 秒超时、采集开始超过 300 秒后不执行、每条运动请求 90 秒等待上限。慢模型只适合停稳后观察的任务，不能追踪快速变化的现场。

### 7.3 停止

```bash
# 阻止后续动作；当前已被接受的动作可能继续到结束。
touch work/task-01/STOP

# 需要取消当前动作时，另一个终端使用相同 SSH 环境：
python3 integration/x1_pear/x1.py cancel
```

Cancel 为资源范围取消，不是物理急停，也不是仅取消某个客户端的动作。因此只用于本任务独占控制时。执行 worker 在已收到本动作 accepted、随后发生异常时会尝试取消；如果结果丢失、网络中断或进程被杀，不能保证取消送达。Ctrl-C、断开 SSH 和关闭模型页面都不等于机器人停止，现场应使用原版 Host/实体急停等既有停止方式。不要用 Disable 或停止电机进程代替常规取消。

## 8. 验证记录与剩余工作

本次机器可读[验证记录](../../work/x1-integration-check-20261210/validation.json)与[最后状态快照](../../work/x1-integration-check-20261210/final-status.json)已保存在项目；它们记录本次检查，不代替下次运行前的实时检查。

| 项目 | 本次结果 |
|---|---|
| 原版协议握手、状态读取 | 真机通过，boot ID 匹配，传感器序号推进 |
| 头摄 / 左手 / 右手 RGB-D | 真机通过，已逐张查看 RGB |
| 左右手同对双目同步差 | 本次分别 0.034 ms / 0.439 ms；不是三路同步指标 |
| pixel_to_3d | 手摄光学坐标和头摄 base 数值投影通过；精度未标定 |
| 动作转换及协议边界 | 15 项离线测试通过；1 cm 示例只生成计划，未发送 |
| OpenAI / PEAR API | mock 通过；真实服务/账户推理未测 |
| 真实运动、取消、抓放闭环 | 未执行，需现场调试 |
| 手摄动态 base_link 投影 | 未实现，需手眼外参 + 同步 FK |
| 长时间运行、高速视频、动态同步 | 未实现；当前为快照版 |

复现测试：

```bash
python3 -m unittest discover -s integration/x1_pear/tests -v
```

故障定位：`Permission denied` 先检查 SSH master/密钥；手摄失败用头部 SSH 中的 `ssh handcam` 确认链路与 `camera-service.service`；头摄失败检查 App 8989；8990 身份或字段错误先检查控制器版本，不能绕过 boot ID 检查。相机订阅超时先查看服务/同步错误，不重启电机控制器。

代码来源：`vendor/wire.py` 取自本机已部署的 `/userdata/katlas-106/source/wire.py`（其内保留原来源说明）；PEAR 原始提示词来自固定提交 `dfcd661046bc4407b98760c41b2fc4356484fbed`，附 [Apache-2.0 许可](LICENSE.pear)。机器人协议参考[快照](../../work/ksystem-protocol-schema.txt)、已部署原版 Host 的二进制 MessagePack 客户端及[厂商指南](../../docs/reference/X1-操控系统开发部署指南.html)。
