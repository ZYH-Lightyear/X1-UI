# X1 双臂任务客户端 · 2026-12-14

当前入口为 `task_execution.py`，官方控制台和标定文件沿用原版本。下文 12 月 11 日的故障记录仅作历史参考。

## 外力停止后继续下发

KSystem 对当前动作返回成功终态 `force_stop_settled` 时，控制台保留任务和录像，丢弃受阻轨迹的剩余部分。下一轮重新采集三路画面和实测位姿，调用模型并向 KSystem 提交新动作。接触次数只用于统计。新动作可能再次接触同一物体，控制器仍按当前配置处理。

- `runtime/console/tasks/<任务ID>/contacts.jsonl` 记录受阻动作块。KSystem 未报告准确执行步数，该项记为 `null`，不计入已确认的 `executed_steps`。控制台更换推理会话以免虚报步数，任务 ID 和录像保持连续。
- RoboAPI 0.5.0 要求步数为整数。步数未知时 SDK 会请求 `/v1/stop`。此时原动作已结束，没有在途动作时适配器只读状态确认停止，不向 KSystem 发送取消。控制台随后读取 `/v1/info`。用户停止、原生故障、通信中断或停止未获确认时不会自动恢复。
- `GET /api/status` 中的 `contact_count` 记录本轮受力结束次数。旧版本的 `predictions.jsonl` 仅包含当时未下发的预测，不参与新任务。适配器与控制台需同时使用新版，旧回执仅有错误文本，无法识别成功终态。

## 规划拒绝后继续评测

[console.sh](console.sh) 加载 [x1_console.py](x1_console.py)，在本进程扩展 roboapi 0.5.0 的双臂策略循环。网页、标定、录像和 SDK 安装文件保持原样。直接运行原版 `roboapi dual-console` 不会加载这个扩展。

只有明确的规划拒绝 `target_unreachable` 或 `stability_violation`，且收到有效的 `interrupted`、执行 0 步、无错误字段的回执，才丢弃整段。在原推理会话中反馈 0 步和中断，重新取三路图像及关节反馈，请求新一轮动作。不会发送旧轨迹的前缀、补发后半段或调用 Stop。连续规划拒绝会继续消耗推理请求，可随时按停止。

每条跳过记录写入 `runtime/console/tasks/<任务ID>/skipped.jsonl`，包含任务轮次、动作块编号、模型请求 ID、请求步数及原因。`GET /api/status` 中的 `x1_skip_unexecuted` 显示扩展是否启用，`skipped_blocks` 统计本轮跳过数。`rounds` 包含跳过的推理轮次，`executed_steps` 只累计已确认的执行步数。不得将跳过算作任务成功。

## 双臂任务的参数来源（2026-12-14）

新版 [task_plan.py](task_plan.py) 将官方 SDK 交给 Robot Client 的每一行双臂法兰位姿转换为 KSystem 的 EE 目标，保持顺序及 30 Hz 参考时间。开合仍按项目的二值夹爪映射执行，保留 `arm_only`、KSystem 规划和原生回执处理。控制器可以按实际动力学约束重新定时。

双臂任务不再指定三轴外力值、关节参考值或笛卡尔速度。协议要求的 `force_threshold_0/1`、`q_ref_0/1`、`rotation_weights_0/1` 均传空数组。单臂回程和标定工具是独立入口，本次未修改。

**真机切换注意事项**　2026-12-14 核对运行配置 `806986c7…` 时，双臂使用 Compliant。该模式未配置外力停止，笛卡尔插值速度参数为 0.5 m/s 和 1.57 rad/s。旧任务请求指定 20 N/轴、0.02 m/s 和 0.15 rad/s。重启适配器会加载新版。历史记录中两次下压在外力采样峰值处，法兰目标仍低约 6–7 cm。切换前需核验接触几何与运动安全，不能直接重放原轨迹。

[离线转换对照](../../work/roboapi-eval-20261214/dual-conversion-check.json) · [三次保护对应的高度记录](../../work/roboapi-eval-20261214/force-review.json)

## 三视角任务录像

使用本项目的 `console.sh` 和 `task_execution.py`。在官方控制台保持录制开启，发起任务即可。独立录制器读取本机控制台的任务元数据和适配器已有的相机与状态缓存，不向机器人发送命令。控制台录制开关按每轮开始时的设置生效。空闲预览、单独操作 Host 和关闭录制后新开的任务不会生成三视角录像。

每轮位于 `runtime/recordings/<任务ID>/run-0001/`，续跑用新的序号。任务 ID 可从官方下载文件名中的 `task-<任务ID>.mp4` 获取。原版下载仍只含头摄。新录像独立保存在本机，清理控制台历史不会删除该目录。可用 `--recordings-dir 路径` 指定位置，或用 `--no-recordings` 停用独立录制。

| 文件 | 用途 |
|---|---|
| `combined.mp4` | 左侧头摄，右上左腕，右下右腕，1920×720 |
| `head.mp4`、`left_wrist.mp4`、`right_wrist.mp4` | 当前配置下每路 640×360，无声 |
| `telemetry.csv` | 按帧记录视频秒数、主机时间、已受理动作 ID、相机帧号、双臂关节角（rad）、实测夹爪开度（原生 0–100）、抓取标记、末端三轴外力（N） |
| `frames.jsonl` | 同一采样点的原始时间戳、帧龄、传感器序号、电机角度、末端位姿及双臂状态 |
| `execution.jsonl`、`chunks/` | 按本轮时间范围截取适配器事件和回执，按原文件名复制动作请求、模型输出及夹爪指令 |
| `run.json` | 任务指令、轮次、起止时间、停止原因、缺帧统计、编码状态及错误信息 |

四个视频共用 10 Hz 软件时间轴，帧号从 0 开始。相机传输上限为每路约 5.5 Hz，连续相同的 `capture_seq` 表示复用了同一源帧。相机无帧或超过 1 秒未更新时显示 `NO FRESH FRAME`。视频时间 12.3 秒对应 CSV 的 frame 123，可通过 action_id 查找同一轮的动作回执。采样时刻和硬件曝光存在时差，10 Hz 采样也可能漏掉短时力峰值。精确停机原因以控制器回执为准。

运行时从 `GET /v1/info` 的 `recording` 查看采集状态。任务结束后后台编码，等本轮 `run.json` 中的 `status` 变为 `ready` 再复制。若为 `partial` 或 `error`，查看 `error` 和原始日志。编码失败会保留临时 MJPEG 文件。磁盘余量低于 512 MiB 时独立录制会结束，不向控制器下发 Stop。未完成发布前请保持客户端运行。

## 启动与状态

先按[项目说明](../../README.md)连接 KSystem。用现有 SSH 复用连接，从项目根目录运行适配器，按实验指定独立的日志目录。例如本轮可用下面的命令。

```sh
integration/x1_roboapi/.venv/bin/python integration/x1_roboapi/task_execution.py --log-dir work/roboapi-eval-20261214/execution
```

再按下文运行 `console.sh`。不要在已有适配器运行时另开实例。Start 只附着已使能的机器人，不自动使能或 Home。Stop 请求取消并保持通电。折叠、全身 Home 和关机仍需分别操作。界面能显示实时画面不代表控制器已获准动作。

- 查看 `GET /v1/info` 的 `control_state`、`observation_ready`、`camera_error`、`motion_enabled`、`motion_active`、`stop_pending`、`stop_error` 和 `review_required`。连接和相机状态分开报告。动作请求必须通过实时状态及相机检查。
- 查看 `GET /v1/diagnostics` 核对实时队列和关节反馈。日志目录的 `execution.jsonl` 记录 `request_rejected`、`not_executed`、`dispatch_withdrawn`、`force_stop_settled`、`protection_stop` 和原生动作结果。新日志中的 `chunk` 对应送审轨迹文件。
- 用户停止、取消、预检暂忙、部分执行及回执不明不走规划跳过分支。没有自动切换躯干 IK。
- 当 KSystem Host 的 Home 抢占正在执行的动作，且原控制器明确回报该动作已取消时，当前任务以 `cancelled` 结束，不估计已执行步数，也不重放。若 Home 仍在运行导致 Stop 返回 503，下次手动发起任务时，控制台先核对控制器启动标识、队列和双臂状态，再通过 SDK 补确认 Stop。仍忙时不会请求推理。
- Stop 先撤销未发动作。若受理回执晚于停止请求，收到后从独立通道取消。仅在新查询确认队列为空、反馈有效、躯干和双臂静止后返回 stopped。2.5 秒内仍未确认时，HTTP 返回 503，后台核验可能继续。应先核对真机和状态，再由官方界面确认停止，不能把 HTTP 超时当作已停。
- 通信丢失等导致动作结果未知时，`review_required=unknown` 仍阻止新动作。核对机器人身份、启动会话、队列、关节和故障，查明结果后再归档 `runtime/review-<machine_id>.json` 和日志目录内的 `unknown-motion.json` 并重启适配器。
- [task_plan.py](task_plan.py) 负责标定绑定、共享轨迹转换和缓存的 schema 校验。[task_receipts.py](task_receipts.py) 负责原生回执分类。[task_execution.py](task_execution.py) 管理实际动作及停止。预览入口保留为独立只读路径。

[历史问题和离线对照](../../work/roboapi-client-audit-20261214/README.md) · [重构后结果](../../work/roboapi-client-audit-20261214/after.json)

---

> 2026-12-11 任务接入更新：双臂标定 16/16 已完成，正式动作入口已接通并真机执行。当前使用 `task_execution.py`，不再使用 calibration-only 或 task-preview。此前 HTTP 409 “All authorized calibration steps consumed” 是启动了标定适配器导致的。下面旧版默认适配说明保留为历史，当前操作以本节为准。

## 2026-12-11 会话容量与 Stop 回执修复

根因已由控制器 hello 确认：`max_sessions=64`、`session_idle_ttl_s=1800`。旧适配器每段轨迹建立新 WebSocket 会话，关闭 TCP 后会话仍保留 30 分钟，导致 `session_capacity`。这不是已证实的服务端泄漏，也不是密码错误。

正式任务现在使用固定的动作连接和独立 Stop 连接，另有固定状态订阅。Stop 通道在动作通道之前建立；动作执行不会占住 Stop 的 RPC 锁。连接按原生协议保持心跳，持续调用不产生新会话。已断开的连接不自动重连、不重放动作。连接恢复使用原 `client_session_id` 和 `server_boot_id`，请求序号从当前纳秒时间开始，避免撞上保留的历史请求编号。

私有会话绑定保存在 `runtime/native-sessions.json`（0600）。**不要在适配器正在运行时让另一个客户端复用同一会话 ID**，否则会替换现有连接。控制器重启、会话过期或更换机器人时，旧绑定可能被拒绝；先核对无动作/新 boot，再更新绑定，不能通过自动重放运动恢复。一次性 `transport.rpc()` 保留给旧工具；持续任务及日常状态检查应使用本服务，避免循环调用旧工具生成新会话。

只读诊断使用现有订阅，不新建控制器连接：

```sh
curl --noproxy '*' http://127.0.0.1:18766/v1/diagnostics
```

查看 `adapter.control_channels` 的健康状态、会话 ID、请求计数，及 `status.actions`、`robot_info.controller_running`。`/v1/info` 另有 `control_connection_error`、`stop_error`。只有动作和 Stop 通道均健康时，`motion_enabled=true`。

如果连接故障修复后官方控制台仍报 `Stop the previous Robot Client action before starting another.`，这是官方客户端保留的旧 `_motion` 记录。确认真机已停稳后，必须从**官方控制台**点击“停止机器人”，让官方客户端收到成功停止回执，再点“启动机器人”和“开始运行”。直接调用适配器 `/v1/stop` 或只重启适配器不会清掉官方进程内的旧动作记录。本入口 Start 在机器人已使能时仅恢复任务控制，不自动回 Home。2026-12-11 已按此流程恢复并实际执行首轮 32 点。

停止成功才返回 HTTP 200 / `status=stopped`；停止失败返回 HTTP 503 / `error` / `stop_confirmed=false`，不再用 HTTP 200 搭配错误的停止回执。原版控制台目前只显示 Stop 的 HTTP 错误码，具体原因看 `/v1/info` 或执行日志。若停止超过官方客户端等待时间，也不能把超时当作已停止。

验证：53 项离线测试通过，包括 100 次请求只创建一个原生会话、动作阻塞时独立取消、断线不重连/不重放、会话恢复不复用请求序号、真实官方客户端停止错误路径。真机 100 次只读请求保持同一会话 ID，Stop 在机器人已静止时返回 200/stopped；未重启 Manipulation、未发送运动指令。证据：`work/upright-cup-20261211/execution/connection-verification.json`、`stop-receipt-repaired.json`。真实运动中的 Stop 抢占只做了模拟验证，未新增真机试动。扶杯任务保持停止。

## 稳定状态前置检查修正

2026-12-11：正式任务前置检查不再要求 `stability_status == stable`。现场停止时是 `warning`，稳定裕量约 0.0993 m，原生停止裕量为 0.06 m；旧适配器把 warning 一律转换为 HTTP 409 “Robot not stable”，这是多余拦截。该字符串判断已从共用 `native.check_idle` 删除，并在本机适配器及持久 RPC worker 中生效。

动作仍交给 KSystem 原生规划/执行判断稳定性；未修改原生稳定裕量、自碰撞、外力或电流保护。控制器忙碌、反馈过期、故障、未使能和其他控制模式检查仍保留。55 项离线测试通过，当前 warning 实测快照已通过新前置检查；本次修改验证没有发送运动。旧 calibration-only 向导有单独的前置检查，不用于正式任务入口。

## 当前任务执行入口

2026-12-11 夹爪适配修正：正式任务采用 `task_gripper_command.mode=binary_close_biased`。按用户说明的 X1 开/关操作方式，RoboAPI 开口量 `<0.9` 发配置的关闭端点 `0`，`>=0.9` 发打开端点 `100`，不再将中间开口直接作为保持目标。0.9 是本项目偏向闭合的命令转换配置，不是厂商阈值，不会据此拒绝或中断任务。保持原生夹爪电流上限；未进行增加夹持电流的修改。

夹爪观测仍反馈实测开口，归一化时裁剪到 `[0,1]`，例如 `100.02 → 1`，不再因端点越界终止任务。原始读数仍见 diagnostics；非有限数不伪装为正常反馈。读数标定、坐标系、相机映射和官方标定 ID 保持一致，命令开关策略独立记录在配置及 `/v1/info.gripper_command` 中。日志同时记录模型原始开口与实际下发端点。57 项离线测试通过，包含此前越界故障与部分闭合/明确释放的回归验证；不等于真机抓取成功。

从项目目录运行（需已有 SSH 复用连接、KSystem 已启动、双臂使能、官方标定文件）：

```sh
cd /Users/zyh/knowin/x1
integration/x1_roboapi/.venv/bin/python integration/x1_roboapi/task_execution.py
```

它占用 Robot Client 18766 端口，与 `server.py`、`commissioning.py`、`task_preview.py` 只能择一运行。官方控制台仍使用原版 `console.sh` 和 `http://127.0.0.1:8080/dual/run`。`GET /v1/info` 应显示 `mode=task-execution`、`motion_enabled=true`、`calibration_profile_verified=true`。默认 `config.json` 的旧验证字段不作为本入口的证据；本入口检查已保存且绑定相同 `calibration_id` 的官方 profile。

官方模型输出法兰轨迹，经既有固定变换得到 EE 目标，再转换到**当前实测 arm_base_link**，调用 KSystem `DualFollowXquatTrajectoryReq`。按用户最新要求，当前 `ik_domain=arm_only`，仅使用双臂 IK，躯干保持当前位置，不可达时不自动切换全身 IK。保留原生 IK、自碰撞规划、动态重定时和外力保护。没有新增位置精度阈值，不再套用旧版 calibration-only 的次数许可。当前未测量桌面碰撞几何，不能把原生自碰撞检查当成桌面避障保证。

2026-12-11 按用户要求，任务轨迹的双臂 `rotation_weights_0/1` 从 `[10,10,10]` 改为 `[]`，按官方接口定义继承 KSystem 配置，当前配置为 `[1,1,1]`，不在适配器硬编码权重。位置容差、原生保护和 `arm_only` 保持不变；用于验证恢复默认姿态权重是否改善规划，不代表已确认不可达问题解决。适配器仍显式设置实测关节角 `q_ref`、三轴 20 N 外力阈值、0.02 m/s 线速度和 0.15 rad/s 角速度；这些是适配层覆盖，不应描述为全部采用控制器默认值。IK 与轨迹求解均由机器人上的 KSystem 执行。

实际动作块按同步有限轨迹执行。HTTP 回执等待原生结束，官方下一轮读取新状态和三路 RGB，再推理。`status=0`、资源 `stage=completed` 且正常到位或 `best_effort_settled/tcp.settled=true` 表示轨迹执行结束；后者保留残差记录，**不宣称末端精确到位或抓取成功**。外力、臂接触、电流停机以及错误/取消仍中断任务；无法确认的结果保存在 `unknown-motion.json`，不得自动重放。

**停止机器人**在本入口的含义是取消当前动作并保持通电静止，不是收拢或释放电机。**初始位置/Home**未在本入口启用；全身 Home 应在 KSystem Host 单独操作。连接或 Start 不会自动回 Home。任务运行时 Host 可查看状态，避免同时从多个控制器下发运动。

真机证据：`work/roboapi-task-handoff/first-task-execution.json` 为首次模型轨迹原生回执；`work/roboapi-task-execution-20261211/execution.jsonl` 保留后续官方循环动作和测量残差。真机任务已实际夹起蓝色木块并移到杯口。期间修正了对已停稳残差结果的误判；一次 arm_only 规划在物理执行前报 target_unreachable，随后启用已授权的原生 auto 躯干辅助并成功执行。最终现场画面显示木块落在杯旁桌面，未完成入杯；用户要求停止并回站立全身 Home。原生动作成功与抓取放置任务成功必须分别记录。

## 以下为初次接入历史说明


# X1 / KSystem → 官方 RoboAPI 控制台

更新：2026-12-11。这里是工作站上的 Robot Client，使用官方 `roboapi==0.5.0` 控制台，不修改官方包，不使用 cuRobo，不替换 KSystem IK。模型调用和任务循环由官方包承担。

## 当前交付状态

**已恢复 SSH，并将真实双臂状态、头摄、左手摄和右手摄接入官方控制台。** 浏览器已看到三路“实时画面”和“就绪”；连续 40 次实时观测全部成功，三路分别取得 38/37/37 个不同采样编号。本次未标定、未试动、未运行云端推理。页面“就绪”表示观测接通，不表示标定与执行验收已完成；运动入口仍锁定。

| 项目 | 当前结果 |
|---|---|
| 官方控制台 | [打开控制台](http://127.0.0.1:8080/dual/run)，浏览器已验证原版页面 |
| 官方本地 Policy 服务 | `http://127.0.0.1:8081`，已启动，尚无可用标定 profile |
| X1 Robot Client | `http://127.0.0.1:18766`，已启动，`motion_enabled=false` |
| 软件环境 | 独立 Python 3.12.13 / RoboAPI 0.5.0，Mac arm64 安装与页面加载通过 |
| 观测实现 | 常驻状态、头摄/双手摄已真机联调；修复 SDK RAW 时钟与普通 monotonic 时钟混用的问题 |
| 动作实现 | 双臂绝对法兰位姿 → KSystem 双臂 EE 轨迹，保留原生 IK/规划及躯干辅助；仅离线验证 |
| 生命周期 | Start/Home/Stop 的排他、取消、结果处理已实现；本机启停/收拢/释放配方未配置，明确拒绝执行 |
| 测试 | 20 项 RoboAPI 适配离线测试；原 PEAR 桥接 15 项回归通过；40 次真机只读观测无错误 |
| 真机与云推理 | 本次 0 次运动、0 次 Home/使能/标定、0 次推理；未上传现场图像 |

完整记录见 [validation.json](validation.json)。控制台“模型已连接”不能作为推理成功证据；它可以反映密钥配置状态。当前云端可见双臂本体只有 `yam`，没有已确认的 X1 专用模型。选择 YAM 是跨本体实验，动作效果仍需验证。

## 启动与连接

本机已安装 `.venv`。其他工作站可按锁定版本安装：

```sh
cd /Users/zyh/knowin/x1/integration/x1_roboapi
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python requirements.lock.txt
```

官方文档推荐 Linux x86-64；本次仅验证了 Mac 上 HTTP 客户端、控制台和离线协议，不宣称全部官方硬件驱动支持 Mac。机器人 ARM 板不安装 RoboAPI，也不需要本地 GPU。

先建立 SSH 复用连接。交互式输入用户确认的 SSH 密码，不把密码写进脚本：

```sh
ssh -M -S /private/tmp/x1-roboapi.sock -o ControlPersist=8h -N root@192.168.88.30
```

另一个终端启动观测适配。**没有 `--allow-motion` 时，所有运动路由均在发送机器人命令前返回 HTTP 423。** 已经使能的 KSystem 可以直接附着读取，不需要先回 Home：

```sh
cd /Users/zyh/knowin/x1/integration/x1_roboapi
.venv/bin/python server.py
```

如果缺 SSH，仅查看本地界面可用 `.venv/bin/python server.py --no-connect`，但不会提供真机观测。当前运行正常连接模式，已去掉 `--no-connect`。进程不会自动重连或重放动作；仅关闭本地进程不代表机器人停止。

SSH 可通过 `X1_SSH_HOST` / `X1_SSH_SOCKET` 覆盖；手摄通过头板上的既有 `ssh handcam` 别名读取。不新增机器人密钥，不修改机器人服务，不占用已有控制程序的启动配置。原生 Manipulation token 只在机器人进程内读取 `/userdata/manipulation/token`，不会发给云端。

第三个终端启动官方控制台：

```sh
cd /Users/zyh/knowin/x1/integration/x1_roboapi
export ROBOAPI_TOKEN_FILE=/private/tmp/x1-roboapi-cloud-token
sh console.sh
```

此处 token 文件是本次为用户已提供的 RoboAPI 云密钥创建的临时文件，权限 `0600`，在项目外。它不同于机器人 Manipulation token。重启电脑后若文件消失，需要重新提供；不要把真实密钥写入 README、配置、提交记录或截图。可指定另一个已有私有文件。控制台任务/录制存入 `runtime/console`，该目录已忽略。

端口为控制台 8080、Policy 8081、适配 18766。8765/8766 在本机已有 Cursor 监听，因此没有占用。覆盖变量见 [console.sh](console.sh)。所有服务仅绑定本机，不对局域网开放。

只读检查：

```sh
curl --noproxy '*' http://127.0.0.1:18766/v1/info
curl --noproxy '*' http://127.0.0.1:8080/api/status
```

`control_state=started` 必须来自真实控制器可用、双臂使能且反馈有效；不是“适配进程启动”的同义词。无数据、旧数据或机器人身份不符会返回停止/不可用。`/v1/observation` 还需要三路新鲜图像。

## 数据与坐标

官方观测包括 `camera_ego/left/right` 三张 RGB data URL，以及 20 维 `state_eepose`：左臂 XYZ 米 + rot6d 六维 + 开度，随后右臂同格式。rot6d 是旋转矩阵前两列按列展开；KSystem 四元数为 XYZW。

相机映射已接通并核对通道：头板 pair 0 / camera 0 → ego；手板 pair 1 / camera 3 → left、pair 0 / camera 1 → right。每路等待至少 15 个不同采样，要求同一双目对左右采样差不超过 2 ms，输出约 5 FPS。JPEG 保持宽高比，宽度 640，不为了匹配 YAM 而拉伸/裁切。`camera_mapping_verified=true` 表示这三路通道映射确认，不代表手眼外参或模型视野标定完成。

相机 `pair_timestamp_mono_ns` 必须与板端 `CLOCK_MONOTONIC_RAW` 比较；本次普通 monotonic 相对 RAW 在头板偏移约 1.52 秒、手板约 1.88 秒，曾导致新帧被误判过期，已修复并补回归测试。不同板的时钟不能直接相减。缓存使用各源帧龄与本机接收时间估计关联，元数据明确 `hardware_synchronized=false`。本次源端帧龄约 28–67 ms，不是端到端显示延迟或全身同步精度。深度不在 RoboAPI 双臂观测必填项中；现有 RGB-D/pixel_to_3d 入口仍在 [PEAR 接入文档](../x1_pear/README.md)。

已读取实际控制器的 `HB100s_v1_26w32_2d` URDF，保存为 [models/controller.urdf](models/controller.urdf)，绑定实际 `model_digest`。当前简化模型中 EE 的父节点分别为 `l_link7/r_link7`；原显示模型中对应 `l_claw_base_link/r_claw_mount_link`。两种模型的固定变换数值一致，右侧矩阵差仅约 5×10⁻¹⁶，见 [model-evidence.json](model-evidence.json)。两侧 EE 固定变换包含约 17.5 cm 的平移，**不能把 KSystem EE 点当成法兰中心**。机械安装面物理中心仍未实测，因此 `geometry_verified=false`。

设 `T_N_B` 为 base_link 在 Robot Client native 坐标中的位姿，`T_F_E` 为 KSystem EE 在法兰坐标中的固定变换：

```text
观测：T_N_F = T_N_B × T_B_E × inverse(T_F_E)
目标：T_B_E = inverse(T_N_B) × T_N_F × T_F_E
```

`arms.*.base_in_native_xyzw` 当前为单位变换，表示暂以 base_link 作为 native 工作坐标；**没有声称已经对齐 YAM 的安装原点**。法兰面物理中心、基座关系、相机视野均待核对。官方双臂轴标定不自动消除安装平移、任意倾斜或视角差异。

夹爪映射为单调分段插值，支持双向映射。厂商指南指出 Host 的 rad 标签有歧义；SOC 示例按 0–100 开度使用。本次执行了文档中的纯传感器查询：M7 开度左约 1.377、右约 1.005，与同期 KSystem 的 1.372、1.004 一致，确认 `gripper_angle` 透传原生开度，不能当作弧度。配置 `[0,100]→[0,1]` 的物理端点和线性关系仍未实测，保持 `gripper_mapping_verified=false`。证据在 `runtime/live-check-20261211/gripper-readback.json`；旧 PEAR rad 命名已更正为 native。

## 动作与停止契约

`POST /v1/actions` 接受且仅接受同步 `left_arm/right_arm [T,9]`、`left_gripper/right_gripper [T,1]`。规划前检查形状、有限值、rot6d、工作区、相邻目标和整个动作块的位移/旋转上限。

转换后一次提交 `DualFollowXquatTrajectoryReq`，两臂 `xquats_0/1` 与 `gpos_0/1` 同长度，`segment_durations_s=1/30`。使用 `base_link`、`ik_domain=auto`、`motion_planning=true`、`completion_policy=settled`，不实现另一个 IK。KSystem 可以重定时拉长轨迹，因此 30 Hz 目标间隔不代表真机严格等速执行；夹爪时序仍需真机验证。

官方 Policy 已切片动作块，适配器不再次切片。默认整块平移范围 ≤8 cm、旋转 ≤0.35 rad，相邻行 ≤2 cm / 0.15 rad，规划线速度 0.02 m/s、角速度 0.15 rad/s。这是初次调试范围，可能拒绝模型较大的动作；不是整个机器人扫掠空间的碰撞保证。

接口先发送接纳 headers，执行期间发送 JSON 空白心跳，最终返回关联的真实结果。只有最终成功回执才返回 `completed` 和 `executed_steps=T`。KSystem 不提供中断时精确已消费行数，结果不明时返回明确错误，不编造部分计数，不自动重放；持久化 `runtime/unknown-motion.json` 阻止下一轮。重启进程不会清除此状态，必须检查现场和日志后处理。

一个非 Stop 动作占用执行槽。Stop 可以抢占，取消本适配器正在执行的资源，等待其结束，再按经审核的配方收拢并释放。取消接口是按资源而非 action ID 定向，故真机运行期间必须独占运动控制，KSystem Host 可用于只读监控。

**当前 `lifecycle.start/home/stop` 均未启用，不能运动。** 已只读查询实际 presets 并准备通过协议校验的 [commissioning-candidates.json](commissioning-candidates.json)，未加载、未执行。候选 Home/折叠会涉及全身，Stop 最后只禁用双臂，身体支撑保持启用；仍需审核实际空间与现场动作后才能采用。缺配方返回明确错误，不会用“收到 Stop”冒充“已收拢并释放”。当前原版页面上的 Home、Stop、标定、运行按钮不应被当作可用的真机控制；软件 Stop 不代替现场急停。

## 接下来还要完成什么

只读检查已完成：SSH、控制器身份和模型、三路实时 RGB、夹爪原生反馈、预设查询和生命周期候选请求。后续仍需要：

1. 确认物理法兰中心、夹爪端点与连续开度映射，设置现场工作区。
2. 验收任务视野：当前头摄主要看到桌沿与机身，两路手摄明显倾斜；画面能读不等于已符合 YAM 模型构图。改变头/手姿态属于运动，需要先确认。
3. 分阶段验证生命周期和双臂方向，再完成官方标定；保持 KSystem IK，允许躯干辅助仍须纳入实际动作范围。

**需要移动时停下问用户。** 先说明哪只手、哪条轴、移动范围、是否涉及躯干、夹爪和回 Home。初次夹爪端点测量和生命周期验证可从原版 KSystem Host 单步完成；不要为进入 RoboAPI 向导而先伪造 verified=true。

上述映射已确认、配置审核完毕并获得对应运动同意后，使用单独的 `config.local.json` 保存本机结果。仅此时才可以启动 `server.py --config config.local.json --allow-motion`。这个参数不会立即发运动，但之后官方启动、Home、Stop、标定和任务按钮都可能实际带动机器人。

官方标定向导包含准备姿态、逐臂方向探测/验证、夹爪开闭与返回动作；默认方向探测幅度约 5 cm，不能将“开始标定”当作只读按钮。官方 profile 默认保存在 `runtime/console/dual-calibration.json`，与 `calibration_id` 绑定。更改机器人、模型绑定、坐标、夹爪或相机配置后 ID 会变化，应重新验收。

完成官方标定后可用无运动自查：

```sh
.venv/bin/roboapi check-dual-calibration \
  --robot-client http://127.0.0.1:18766 \
  --profile runtime/console/dual-calibration.json
```

之后才进入用户已允许的自动任务循环。首次真实模型执行还需确认相机视野和 YAM/X1 的跨本体差异；本次未进行该步骤。

## 文件与测试

| 文件 | 职责 |
|---|---|
| `server.py` | 官方 Robot Client HTTP、运动锁、接纳和 Stop 抢占 |
| `backend.py` | 实时缓存、身份/新鲜度检查、执行结果和不确定状态 |
| `geometry.py` | 法兰与 EE、rot6d、夹爪分段映射、轨迹约束 |
| `native.py` | KSystem 鉴权、boot ID、accepted/result 关联 |
| `worker.py` / `transport.py` | SSH 内存工作进程，状态和相机订阅 |
| `settings.py` / `config.json` | 调试前配置校验与未标定默认配置 |
| `console.sh` | 原版控制台启动入口 |

```sh
.venv/bin/python -m unittest discover -s tests -v
```

测试只使用模拟硬件、历史离线夹具和临时 loopback HTTP，包含真实官方 `DualRobotClient` 及实际 KSystem JSON Schema 校验。测试夹具绝不接入正在运行的观测服务。它们不能证明真机运动精度、抓取成功率或机械安全。

参考：[官方安装](https://developers.pokebot.com/zh/docs/roboapi/latest/install)、[双臂 Robot Client](https://developers.pokebot.com/zh/docs/roboapi/latest/dual-robot-client)、[双臂接入](https://developers.pokebot.com/zh/docs/roboapi/latest/connect-robot)、[前期 API 调研](../../docs/RoboAPI-KSystem-development.md)。
