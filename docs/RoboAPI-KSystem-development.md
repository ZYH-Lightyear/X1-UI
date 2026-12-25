# RoboAPI 接入 X1 / KSystem：开发方案

核对日期：2026-12-11。本文依据官方最新版文档、本账户实际返回的模型 schema、RoboAPI 0.5.0 源码，以及现有 X1 实现。**已安装并打开官方控制台，完成本地适配及离线测试；已接通真实双臂状态与头/左手/右手相机，但尚未完成标定或运动。没有创建推理会话、上传现场图像或发送机器人运动命令；密钥未保存到项目。**

最新启动、接口、验证记录和待办见 [X1 RoboAPI 接入说明](../integration/x1_roboapi/README.md)。官方页面已运行于 [本机 8080](http://127.0.0.1:8080/dual/run)，当前已恢复 SSH 并接入实时观测，运动入口保持锁定。下面保留开发依据，实际文件结构以新说明为准。

## 1. 当前账户能用什么

Base URL 为 `https://api.pokebot.com/v1`。已用提供的密钥成功查询：

| 请求模型 ID | schema 的底层模型名 | 状态 / 原始输出 | 本次开放本体 |
|---|---|---|---|
| `poke-aurora-dual` | `poke-aurora-dual-1110` | 20 维 / 50×20 | 仅 `yam`，4:3 参考构图 |
| `poke-aurora-mono` | `poke-aurora-gauss-1030` | 8 维 / 40×8 | schema 未要求双臂本体绑定 |
| `poke-aurora-preview` | `poke-aurora-gauss-1030` | 8 维 / 40×8 | 同上；不能根据 preview 名称当成双臂模型 |

后续双臂调用仍使用公开 ID `poke-aurora-dual`，不是把底层名替换进去。升级时重新查询 schema。本次结果保存在[模型列表](../work/roboapi-discovery-20261211/models.json)、[双臂 schema](../work/roboapi-discovery-20261211/poke-aurora-dual-schema.json)、[双臂本体列表](../work/roboapi-discovery-20261211/poke-aurora-dual-robots.json)。

**当前列表没有 X1/HB200。** 官方允许对未列出的机器人尝试最接近构型，但不保证策略效果。选择 `yam` 是跨本体实验，不会把 X1 变成 YAM。正式接入前需要确认法兰基坐标约定、安装布局、相机和夹爪差异，最好向厂商确认是否有 X1 模型或适配配置。[双臂接入说明](https://developers.pokebot.com/zh/docs/roboapi/latest/connect-robot)

## 2. 推荐开发路线

**按最新讨论，主路线调整为直接使用官方 `roboapi dual-console`。我们开发 X1 Robot Client 与 KSystem 适配，复用官方界面、会话、模型调用、标定和执行回执流程。下面直接云端 API 的代码路线作为可选调试工具，不再作为必须先实现的产品模块。**

官方文档已说明相机预览和完整任务循环，但未确认网页具有“只推理、预览动作而不下发”的模式。官方 quickstart 已提供仅打印动作、提交零步回执的示例；若需要这一调试步骤，复用示例或本地 Policy 即可，不必另造完整控制台。不能通过伪造 Robot Client 的 completed 回执来模拟预览。[官方只读推理示例](https://developers.pokebot.com/zh/docs/roboapi/latest/cloud-quickstart)

保留 KSystem 的 IK、运动规划、电机反馈和躯干协调能力。在工作站开发 **X1 Robot Client + RoboAPI 会话适配层**，不要把现有 PEAR 客户端仅改个 base_url。

```mermaid
flowchart TD
  UI[任务与日志界面] --> Session[RoboAPI 会话管理]
  Obs[同步观测缓存] --> Session
  Session <--> Cloud[Poke-Aurora 云端模型]
  Session --> Targets[绝对位姿动作块校验与坐标转换]
  Targets --> Executor[双臂及夹爪同步执行器]
  Executor --> KS[KSystem 现有 IK 与规划]
  KS --> Robot[X1 电机与实测反馈]
  Robot --> Obs
  Cameras[头摄与两路手摄] --> Obs
  Executor --> Receipt[实际派发行数与执行回执]
  Receipt --> Session
```

两条入口分阶段使用：

1. **开发期直接云端 API：** 实现鉴权、模型发现、输入编码、会话与回执，先生成动作文件和轨迹预览。Mac 可以做 HTTP 客户端开发，不需要 GPU。
2. **首轮策略效果测试：** 实现官方双臂 Robot Client，使用 RoboAPI Python 包完成双臂标定和自查，再接官方 dual-console 或本地 Policy 服务。Policy 服务处理已标定的 EE 轴转换，自有程序继续负责 KSystem 执行。官方文档环境是 Linux x86-64、Python 3.10–3.12；本次已实测 Mac arm64 / Python 3.12.13 能安装 0.5.0 并打开官方控制台，不代表全部硬件驱动也受支持。机器人 ARM 板不安装此包。[安装要求](https://developers.pokebot.com/zh/docs/roboapi/latest/install)、[双臂接入](https://developers.pokebot.com/zh/docs/roboapi/latest/connect-robot)

单臂 `new-embodiment` 的 arm/gripper/camera 插件路线不是这次双臂工程的主入口。也不需要为了示例改用 YAM SDK 或其 IK。原版 KSystem Host 继续用于监控和人工调试，但运行任务时不要让多个程序竞争运动控制。

## 3. 与已有 PEAR 接口的差别

| 项目 | 已有 PEAR 风格实现 | RoboAPI 双臂接入 |
|---|---|---|
| 模型请求 | 普通多模态消息，自定义 X1 system prompt | 固定 instruction/state 观测契约，会话必填 |
| 位姿 | XYZ 厘米增量 + Euler 弧度增量 | 法兰绝对 XYZ 米 + rot6d |
| 夹爪 | width 正负号选择开闭端点 | 连续归一化开度，0 闭合、1 张开 |
| 输出 | 一次下一步动作 | 一块同步双臂动作，当前原始 schema 为 50×20 |
| 响应解析 | JSON 文本块 | `execute_actions` tool call 的 `arguments.output` |
| 执行 | 手臂到位后再做夹爪 | 同行双臂及夹爪目标按轨迹时序协调 |
| 历史反馈 | 本地状态/动作文本 | 原始 assistant 消息 + 对应 tool 回执 + 新观测 |

本服务只支持规定的 Chat Completions 协议，不支持 `/responses`，也不要沿用 Astra 的 reasoning 参数、PEAR 的 chat_template_kwargs、max_tokens 或自定义 tools。响应固定提供 `execute_actions`，由本地程序解析和执行。[生成动作 API](https://developers.pokebot.com/zh/docs/roboapi/latest/api-create-chat-completion)

## 4. 开发模块及现有代码复用

已创建以下适配模块；云会话、模型调用、任务循环和标定 UI 使用官方包，不重复开发：

```text
integration/x1_roboapi/
  server.py             # 官方 localhost HTTP Robot Client、运动锁和 Stop 抢占
  backend.py            # 缓存、执行与真实回执、不确定结果持久化
  geometry.py           # 法兰 / EE、quat / rot6d、夹爪分段映射与轨迹界限
  native.py             # KSystem wire 接入和 action/boot 关联
  worker.py             # 常驻状态和三路相机的 SSH 内存工作进程
  transport.py          # SSH 传输，不在机器人安装文件
  settings.py           # 调试配置检查
  config.json           # 未标定、运动锁定的默认配置；不含密钥
  console.sh            # 官方 dual-console 启动入口
  tests/                # 20 项离线测试，含真实官方客户端联调
```

可复用当前[wire 编解码](../integration/x1_pear/vendor/wire.py)、[状态读取及相机 SDK 路径](../integration/x1_pear/remote.py)、控制器 boot ID 和结果关联思路。不要复用 `x1.py` 的增量 `plan()` 或文本 `parse_action()` 来解释 RoboAPI 输出。

### 4.1 观测层

双臂 state 每臂 10 个值，左在前、右在后：

```text
[x, y, z, r00, r10, r20, r01, r11, r21, gripper]
```

rot6d 是旋转矩阵前两列按列展开，不是前两行，也不是 Euler 角。四元数先按 KSystem XYZW 正确转矩阵，再编码；解码时校验有限数、两列长度/正交性和退化情况，再恢复第三列与四元数。不得把 RoboAPI Python `infer_dual` 所用 WXYZ 与直接云端 rot6d 混淆。[观测契约](https://developers.pokebot.com/zh/docs/roboapi/latest/inputs)

图像顺序固定为头、左腕、右腕。现有 JPEG 读取路径可沿用，但此前采集约 11.4 秒，且左右手顺序订阅。新版本应保持三路订阅常驻，缓存各路采样标识和接收时间，组装与双臂状态关联的观测，过期数据不交给执行环。不能把不同板的 monotonic 时间直接相减后宣称同步。

当前 X1 图片为 1280×720（16:9）；本账户 `yam` 参考为 4:3。API 接受不代表构图匹配，不应直接拉伸、裁切成 4:3 来消除告警。按参考核对工作台、两只夹爪和目标可见性；现有头摄样例主要看到桌沿和机身下方，需要重新评估视野。[硬件与相机要求](https://developers.pokebot.com/zh/docs/roboapi/latest/dual-hardware)

基础推理只需 RGB 和状态，schema 没有深度字段。现有深度和 pixel_to_3d 可以继续用于本地几何检查，不必作为首次 API 接入前置模型依赖。

### 4.2 法兰与躯干

RoboAPI 使用法兰中心，不能把 KSystem 当前 EE、指尖 TCP 或相机中心当成同一个点。需要查清 URDF/控制器 EE 定义，建立每臂固定变换 `T_E_F`，以及模型工作坐标到 KSystem 基座的变换。以直接云端接入为例：

```text
T_model_flange = T_model_base × T_base_ksystemEE × T_ksystemEE_flange
T_base_ksystemEE_target = inverse(T_model_base) × T_model_flange_target
                           × inverse(T_ksystemEE_flange)
```

若使用官方本地 Policy，明确由哪一层做哪次转换，避免重复套用标定。RoboAPI 的 YAM 坐标定义也不能仅凭名称照搬 PEAR 的 YAM prompt。

官方双臂向导主要处理平行轴交换/反向，不自动解决任意倾斜、安装位置或模型基坐标差异。先在固定躯干姿态下完成标定与方向验收，再接入你已允许的躯干辅助。躯干运动后继续使用实测 FK，不能把初始 `arm_base→base_link` 变换永远固定；头摄随躯干变化造成的模型视角偏移也需实测。[标定范围](https://developers.pokebot.com/zh/docs/roboapi/latest/connect-robot)

### 4.3 夹爪

KSystem 的 `gripper_angle` 是原生值，不能因字段名称或 Host 的 rad 标签就认定单位为弧度；厂商指南明确指出这种歧义，SOC 示例使用 0–100 开度。RoboAPI 要求连续归一化开度。新实现已有分段单调双向映射，但 `[0,100]→[0,1]` 仍为待核对候选，未标记为物理验证通过。需要核对单位、每侧开闭端点及中间开度，检查接触、电流和异常。旧 PEAR 的配置和状态字段已改为 native，旧 rad 命名配置会拒绝加载，避免错误单位继续传播。

### 4.4 动作块执行器

不要把 50 行绝对目标循环送进旧的单步增量执行器。先验证整块数组、坐标、步间变化、工作区和双臂/夹爪时序，再交给 KSystem 统一排程。

本地协议快照存在 `DualFollowXquatTrajectoryReq`，具有 `xquats_0/1`、`segment_durations_s`、`gpos_0/1`、`ik_domain` 等字段，可作为候选后端。**字段存在不等于已验证满足 RoboAPI 的节拍、夹爪同步和部分执行计数要求**。需进一步核对规划是否重定时、夹爪数组如何对齐、动作被取消时如何得到已派发行数。参考[协议快照](../work/ksystem-protocol-schema.txt)。

官方建议按 30 Hz 消费同步行；应在机器人侧或同网低延迟执行进程内持有一段缓冲，不逐行新建 SSH。仍由 KSystem 做 IK/规划，可用其全身辅助；不将逐臂 Servo 简单拼成未经验证的双臂全身控制。模型的 raw 50 行与官方 Policy 默认 `[10,42)` 的 32 行要区分：选择路径后记录实际交付范围，不能两层重复截取。[Robot Client / Policy](https://developers.pokebot.com/zh/docs/roboapi/latest/dual-robot-client)

## 5. 会话与回执

```text
POST /sessions {model, robot}
  → 保存 session_id / next_turn
POST /chat/completions {model, metadata, messages}
  → 校验 request_id / turn / next_turn / action_shape
  → 保存完整 assistant tool_call
  → 预览或执行目标块，记录实际派发行数 N
下一轮：原始 assistant + tool 回执 + 新 user 观测
结束：停止本地派发 → 提交最后回执 → POST /sessions/{id}/close
```

首轮只预览时回执为 `executed_steps:0,status:interrupted`。全部行实际派发且相应执行周期结束才报告 completed；它仍不等于物理到位或抓取成功。超时后查询 session/turn/request，不盲目重发推理，更不能自动重放旧动作。同一会话一次只保留一个在途推理请求。[会话协议](https://developers.pokebot.com/zh/docs/roboapi/latest/model-contract)

日志保存会话/请求/轮次、schema 版本、观测来源时间、动作原数组、坐标转换后目标、实际派发行号、KSystem action ID、终止原因和测量反馈；不记录 Authorization 头。每次动作块结束后读取真实状态，不能用模型预测作为下一轮 state。

## 6. 官方控制台的生命周期不能直接套用

X1 Robot Client 应监听本机回环地址，例如 `127.0.0.1:8765`。接口包含 info、observation、actions、start、home、stop。

需要特别设计的是：官方 `start` 会启用并回 Home，`stop` 会停止、折叠并解除控制；这不等于 X1 的网络连接/断开，也不等于 KSystem Cancel。官方“停止任务”则等待当前块结束并保留本体运行。X1 的安全折叠、姿态保持和停机过程未验证前，不要把这些接口实现为假成功或直接 Disable。[生命周期契约](https://developers.pokebot.com/zh/docs/roboapi/latest/dual-robot-client)

当前只做查询和开发，不因打开文档或安装包自动开始 Home、标定或试动。需要实机标定时再明确动作范围；用户已允许的自动任务循环不改变这些按钮的实际动作含义。

## 7. 开发顺序与验收

| 阶段 | 交付 | 通过条件 |
|---|---|---|
| 0 模型发现 | schema、本体和模型配置 | 已完成只读查询；不宣称 X1 原生支持 |
| 1 数据适配 | 常驻 RGB/状态、20 维编码、离线测试 | 左右/轴/法兰/夹爪正确，帧龄可检查 |
| 2 只读推理 | 建会话、取动作、预览、零步关闭 | 不发运动；完整保存 tool call 与回执；不靠“不要动”prompt 保证静止 |
| 3 运控适配 | Robot Client、同步块执行、取消与计数 | 先模拟测试；随后限定范围真机验证，不虚报执行行数 |
| 4 官方标定 | 运行双臂向导与自查，固定 calibration_id | 标定归属正确，现场方向和夹爪确认 |
| 5 首任务 | 单个静态物体的小范围桌面任务 | 日志可还原，异常停止、无自动重放 |
| 6 扩展 | 躯干协同、更多对象和长任务 | 更新动态变换，重新评估视角及稳定性 |

这里的 phase 2 是请求格式与动作预览联调；首次真机策略效果测试仍按官方要求完成双臂标定。优先把数据和执行契约做对，再衡量策略效果，不把模型响应成功率当作操作成功率。

## 8. 安装与下一步命令模板

HTTP 客户端环境可以先独立准备：

```bash
python3 -m venv .venv-roboapi
source .venv-roboapi/bin/activate
python -m pip install openai numpy pillow
export PLATFORM_BASE_URL=https://api.pokebot.com/v1
export PLATFORM_MODEL=poke-aurora-dual
# PLATFORM_API_KEY 从本机凭据管理或环境注入，不写进源码。
```

完整官方环境放在 Linux x86-64 控制电脑，按安装文档安装 `roboapi` 并记录实际版本；Robot Client 和 Policy 放在同一台机器的 loopback 上，Mac 用 SSH 转发访问控制台。暂不直接安装在机器人控制器环境，避免干扰已有依赖。无需部署 Poke-Aurora 权重或购置模型推理 GPU。

**目前已实现 X1 Robot Client 主体并连接本机官方控制台。** 20 项离线适配测试通过，40 次真机只读观测无错误，官方页面已显示三路实时画面；已核对原生夹爪单位和实际模型固定变换，并准备未启用的生命周期候选请求。下一步是物理标定、任务视野和生命周期的现场验证。需要实际标定、Home、夹爪或其他试动时，再展示具体请求并征求用户同意。详见 [交接文档](../integration/x1_roboapi/README.md)。
