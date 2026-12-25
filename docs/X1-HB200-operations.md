# X1 / HB200 连接与使用说明

核对日期：2026-12-10。适用于本项目连接的机器人 `192.168.88.30`，不是其他机型的通用配置。

**操作约定：手工调试运动前确定动作范围；PEAR 任务已获准自动循环并允许 KSystem IK 带动躯干，任务启动后不逐动作询问。当前接入准备阶段不启动真实任务。启动、停止或重启电机控制器也可能影响姿态保持。** 本文中的动作请求是操作参考，不会随打开文档自动执行。

交接入口：[相机、状态、模型与动作接入说明](integration/x1_pear/README.md) · [PEAR 方法 / system prompt / Astra 替代](docs/PEAR-method-and-prompts.md) · [PEAR 部署调研](docs/PEAR-KSystem-deployment.md)。

RoboAPI 实现与启动见 [X1 Robot Client / 官方控制台交接文档](integration/x1_roboapi/README.md)；设计依据见 [接入方案](docs/RoboAPI-KSystem-development.md)。2026-12-11 已启动 [官方控制台](http://127.0.0.1:8080/dual/run) 并接通真实双臂状态和三路相机，20 项离线测试及 40 次连续真机只读观测通过；运动入口仍锁定，未做这套适配的真机标定、推理或运动。

Ora 9B 的独立接入见 [X1 离线预览与 RUA-Gym 权重说明](integration/x1_ora/README.md)。该入口只取图、推理和生成 KSystem 请求预览，不发送动作。

## 1. 当前系统由哪几部分组成

| 部分 | 职责 | 当前入口 |
|---|---|---|
| KSystem Host | 浏览器操作界面，查看遥测、调试动作、设置桌面和行为树 | [打开上位机](http://192.168.20.212:28888/ksystem-host/) |
| KSystem App | 组织感知、行为树、标定、桌面设置等功能，调用操控服务 | `ws://192.168.88.30:8989/` |
| 独立 Manipulation | 运动规划、资源管理、电机控制、实时关节反馈 | `ws://192.168.88.30:8990/manipulation/v1` |

本机已经采用分开的 App 和操控服务：

```text
KSystem Host ──8989──> KSystem App ──8990──> Manipulation ──> 电机
      └────────────────8990───────────────────┘
```

Host 的 Manipulation 面板可以直接连接 `8990`。App 的其他功能通过页面顶部的 `8989` 连接使用。两处 Connected 分别代表各自的连接，不应混为一谈。

**这台机器启动 App 不需要停止 Manipulation。** 板端 App 的 `[manipulation.client]` 已指向 `127.0.0.1:8990`，由它复用现有控制器。较早使用指南中的“两个控制器互斥、先停再切”描述，不应直接套用到这台机器目前的部署。

目前使用的部署：

- Manipulation 发行包：`hb200s-v2-manipulation-linux-aarch64-v0.1.4`。其内部二进制版本仍显示 `0.1.0`，不代表启动了另一个包。
- 原有 KSystem App：部署清单版本 `0.15.20`，安装说明记录 commit `b5dac2491b8a86ccc6592eef5e8543a1cb8bb42b`，清单标记为 development 部署。
- 机器人模型：`HB100s_v1_26w32_2d`，控制器 profile 为 HB200。
- 本次没有重新安装、升级固件或修改原部署配置。

## 2. 正常连接流程

### 2.1 网络和 SSH

电脑需要能访问机器人 `192.168.88.30`，同时能访问托管上位机的内网地址 `192.168.20.212:28888`。浏览器会直接连接机器人，网页能打开不代表机器人网络一定可达。

在电脑终端执行：

```bash
ssh root@192.168.88.30
```

使用现有 SSH 登录凭据。**下文运维命令均在机器人 SSH 终端执行。** SSH 密码、App 连接密码、Manipulation Token 是不同的凭据。

### 2.2 检查 Manipulation

```bash
/userdata/manipulation/current/bin/manipulation-deploy-session status
```

正常时返回 JSON，包含 `"ready":true`。已有健康服务时不要重复启动。

只有确认控制器未运行、现场允许启动时，才执行：

```bash
/userdata/manipulation/current/bin/manipulation-deploy-session launch
```

这是本次实际启动成功使用的命令。**`launch` 会停止已有控制器再启动，不是无副作用的“确保运行”命令。** 若服务正在运行但状态不健康，先查日志，不要反复 launch。

### 2.3 检查或启动本地 KSystem App

先检查：

```bash
tmux list-panes -t ksystem-head -F 'pid=#{pane_pid} dead=#{pane_dead}'
ss -lntp | grep -E ':(8989|8990) '
systemctl is-active camera-service.service
```

本次正常状态为：App pane `dead=0`，App 监听 `8989`，Manipulation 监听 `8990`，相机服务为 `active`。

本次准备了一个本地 App 启动脚本：

```text
/userdata/ksystem/run/local-app-check-20261210/start-local-app.sh
```

它使用原有 App 程序、模型、技能和配置环境，仅把板端配置复制成临时文件并移除 `brain` 组件。原部署文件没有改变。

启用的组件：`manipulation`、`perception_main`、`frame_context`、`calibration`、`table_setup`、`bt_engine_main`。

**当 Manipulation 健康、相机 active、App 没有运行且 8989 空闲时**，可用以下命令恢复本次本地运行方式：

```bash
tmux new-session -d -s ksystem-head -n runtime \
  'exec /userdata/ksystem/run/local-app-check-20261210/start-local-app.sh'
tmux set-option -t ksystem-head remain-on-exit on
```

如果提示 session 已存在，不要直接杀掉它重试；先查看 pane、端口和日志。死 pane 不代表一个仍正常运行的 App。

该脚本绑定本次部署，后续升级 App 后需要重新核对。当前启动没有配置成开机自动启动；退出 SSH 后，tmux 内的进程仍会运行。

原有 `/userdata/ksystem/bin/ksystem-launch-tmux head` 会加载原配置，其中包含连接远程 KRA 的 Brain。**它与本次本地模式不同，暂不作为本说明的日常启动命令。** 原配置的 Brain 入口为 `ws://192.168.30.200:2856`；启用前需确认远程任务接收范围。

### 2.4 连接 Host 顶部的 App

1. 打开 [KSystem Host](http://192.168.20.212:28888/ksystem-host/)。
2. 页面顶部地址填 `ws://192.168.88.30:8989/`，点击 **Connect**。
3. 出现“机器连接密码”时，使用当前 App 的 `debug_password`。可在机器人上查看：

   ```bash
   grep '^debug_password' /userdata/ksystem/current/configs/common/runtime.toml
   ```

4. 成功标志为 **已连接: supervisor.debug**。Dashboard 应能发现 `table_setup`、`calibration`、`bt_engine_main`、`perception_main` 等服务。

没有建立 SSH 端口转发时，不要填 `ws://127.0.0.1:8989/`；它指向电脑自身。

### 2.5 连接 Manipulation 面板

1. 进入 **Manipulation**。
2. 打开 **Manipulation connection settings**。
3. Service URL 填：

   ```text
   ws://192.168.88.30:8990/manipulation/v1
   ```

4. Token 在机器人上查看，复制到 Token 输入框：

   ```bash
   cat /userdata/manipulation/token
   ```

5. 点击 **Connect Manipulation**。

不要把 Token 放到网页 URL、截图、公开日志或代码仓库里。

## 3. 每次运动前怎么看状态

打开 [Manipulation → Status](http://192.168.20.212:28888/ksystem-host/manipulation?section=status)。

| 检查项 | 本次正常显示 | 含义 |
|---|---|---|
| 连接 | Connected · live telemetry | 正在接收控制器遥测 |
| 传感器 | SENSOR LIVE，sequence 持续增加 | 数据没有停在旧样本 |
| 电机反馈 | 21 / 21 valid | 21 个电机反馈有效 |
| 双臂故障 | Faulted: NO | 控制器未报告双臂故障 |
| 稳定性 | STABLE | 模型计算的稳定性状态正常 |
| 空闲状态 | running false · finished true | 没有动作正在执行，不是进程停止 |

这些检查不替代现场检查：动作会经过的区域、桌沿、人员和线缆仍需要确认。界面显示环境体素，也不等于所有运动都已启用环境避障。

## 4. 已验证的两个姿态

下面两个动作都在本次会话获得单独同意后，以 `speed_scale=0.1` 执行成功，并检查了动作完成回执和遥测。它们不是每次连接后必须执行的初始化动作。

操作入口：**Manipulation → Control → Advanced Request Workbench → Preset Whole Body Move**。

### 4.1 站直 standing

身体展开站直，同时调整双臂和头部：

```json
{
  "PresetWholeBodyMoveReq": {
    "preset": "standing",
    "speed_scale": 0.1,
    "mode": null,
    "motion_planning": true,
    "execution_policy": "replace"
  }
}
```

### 4.2 全身 home

身体相对 standing 降低、前倾，双肘外展，夹爪摆到身体前方：

```json
{
  "PresetWholeBodyMoveReq": {
    "preset": "home",
    "speed_scale": 0.1,
    "mode": null,
    "motion_planning": true,
    "execution_policy": "replace"
  }
}
```

这里是 **全身 home**，不同于只把双臂摆到 home。站直时只执行双臂 home，夹爪会抬到较高的位置。

![站直、双臂 home、全身 home 对照](work/pose-preview/home-comparison.png)

图为实际预设和本地 URDF 的离线目标姿态示意，不是实时相机画面；省略外壳，不能作为路径无碰撞的证明。

### 4.3 如何执行和判断结果

1. 确认实际姿态、现场空间、目标请求和速度，再获得动作同意。
2. 粘贴请求。`Valid MessagePack request envelope` 只表示格式有效。
3. 点击 **Run request**，在确认框点 **Run** 后才真正发送动作。
4. 等待 `Last Success`、`completed`、`0 PENDING`，再去 Status 检查 `running false`、`finished true` 和故障状态。
5. 报错先检查完整结果和日志；不要连续重发，不要为了通过而关闭碰撞或稳定性检查。

`speed_scale=0.1` 是相应配置速度的 10%，不是固定的厘米/秒。`motion_planning=true` 启用轨迹优化；其通过不构成对所有现实障碍的保证。

不要仅凭虚拟键盘的名称执行：键位可以修改，随包示例的 `9 · table` 实际调用全身 `home`，且示例速度比例是 `1.0`。

## 5. 桌面作业怎么开始

已打开的入口：[Table Setup](http://192.168.20.212:28888/ksystem-host/table-setup)。也可从 **Add panel → Table Setup** 打开。

本次已经验证：App 加载了桌面设置服务，页面显示 `service available`。

**尚未完成：** 页面提示 `desktop_grid.yaml` 与 `desktop_grid_modes.yaml` 未配置；Table Setup 页面冻结 RGB-D 流程、桌面区域保存及抓放技能未验证。随后已通过程序验证头摄和双手 RGB-D，见[相机接入说明](integration/x1_pear/README.md)，这不等于本页桌面设置已经完成。

建议按顺序推进：

1. 查看相机画面，确认完整桌面可见。如果需要转头或调整躯干，单独确认该动作后再控制，不直接硬掰已使能的关节。
2. 点击 **Capture frozen RGBD** 获取冻结画面。这个按钮采集图像，不是移动头部的命令。
3. 按左上、右上、右下、左下设置桌面四角，设置网格行列。
4. 使用 **Prepare / preview** 检查投影，再 **Save grid**。
5. 设置放置区域、使用哪只手和相关参数，再 **Save modes**。
6. 桌面配置完成后，先验证单个目标和小范围动作，再尝试完整抓放流程。

配置保存到机器人 `/userdata/hb200n6_cfg`。保存会替换对应 YAML 文件，页面没有自动备份/回滚步骤。当前配置的桌面深度源是远程服务，服务入口可用不等于深度推理已可用。

全身 home 只是一个预设姿态，**不会自动适配桌高、桌沿距离或物体位置**。不要把进入 home 理解为已经可以直接伸手抓取。

## 6. 后续机械臂操作入口

| 需求 | 请求/功能 | 使用注意 |
|---|---|---|
| 单臂小步上下、前后、左右移动 | `DeltaMoveReq` | 显式指定手臂和坐标系，初次从小步长开始 |
| 把夹爪移动到指定位置和朝向 | `XquatMoveReq` | 需要 XYZ、姿态、坐标系及速度 |
| 双臂同步移动 | `DualXquatMoveReq` 等双臂请求 | 不用两条互不协调的单臂指令替代同步规划 |
| 沿多个目标点运动 | `FollowXquatTrajectoryReq` | 检查每段路径和执行时序 |
| 夹爪开合 | `SetGripperReq` / Gripper 区域 | 闭合完成不必然代表抓住物体 |
| 编排完整任务 | App 的 Behavior Tree / BT Runtime | 技能已加载不代表感知、目标和现场条件都满足 |

默认键盘示例是 W/S 对应 ±X、A/D 对应 ±Y、R/F 对应 ±Z；以实际绑定 JSON 为准。**Run & Arm 会启用实体键盘快捷键。** Keyboard off 也不意味着鼠标操作按钮失效。

不要使用全电机 Disable 作为常规停止办法；失去力矩可能使机器人下坠。Hold、Cancel、停止 App、停止控制器和物理急停是不同操作，不能相互替代。

## 7. 日志与故障定位

Manipulation 最近日志：

```bash
/userdata/manipulation/current/bin/manipulation-deploy-session logs
```

持续查看：

```bash
tail -f /userdata/manipulation/logs/manipulation.log
```

本次本地 App 日志：

```bash
tail -n 120 /userdata/ksystem/run/local-app-check-20261210/app.log
```

App tmux pane 状态：

```bash
tmux list-panes -t ksystem-head -F 'pid=#{pane_pid} dead=#{pane_dead}'
```

| 现象 | 首先检查 |
|---|---|
| 网页打不开 | 电脑到 `192.168.20.212:28888` 的内网连通性 |
| 顶部 App 未连接，Manipulation 已连接 | App 是否启动、8989 地址和 App 连接密码 |
| 顶部已连接，但 Manipulation 离线 | 8990 服务、完整 `/manipulation/v1` 路径和 Token |
| SENSOR STALE / 序号不增加 | 底层传感器、USB/Router 通信；不要继续发动作 |
| `0x010C ... unsupported_or_rejected` | 本机电机模式查询的兼容问题；结合关节数据有效性判断，不能只凭这条日志认定全部通信中断 |
| 动作失败 | 记录动作 ID、完整错误、失败阶段、目标请求及当时姿态，再分析 |
| Table Setup 可用但无法采集/预览 | 相机订阅、深度服务、标定和实际返回错误 |

历史问题：本次遇到过 USB/传感器反馈中断，机器人重启后反馈恢复，随后控制器启动成功；尚未证明底层中断的物理根因已永久消除。早前旧测试工具的升降 `KP1_RET_ERR`，也不能仅凭后来的站立成功就宣布该旧接口已修复。

## 8. 停止服务的边界

**以下操作本次整理时没有执行。服务停止不是急停，也不要在动作执行中随意停止进程。**

只停止本次本地 App，可在确认没有任务后向其 tmux 前台进程发送中断：

```bash
tmux send-keys -t ksystem-head:runtime C-c
```

停止 App 不会自动停止独立 Manipulation，也不保证取消已被控制器接受的动作。

如果确实要停止电机控制服务，在现场已做好姿态支撑和停机准备后执行：

```bash
/userdata/manipulation/current/bin/manipulation-deploy-session stop
```

不要直接断开 SSH 来判断服务是否停止；它们都在后台运行。重新连接或重启 App 也不需要自动再执行 standing/home。

## 9. 可以不用上位机吗

可以。自己的 Python/C++ 程序或简化界面可以调用 Manipulation，App 也可以通过行为树调用它。

- 原生接口是 **WebSocket 二进制 MessagePack**，不是 HTTP REST，也不是向 WebSocket 直接发送 JSON 文本。
- 客户端需要 Token 认证、握手、请求编号、启动实例标识和动作结果处理。
- 本次已用 Python 成功查询 `get_status`、`get_robot_info`；真实 standing/home 动作通过 Host 执行。
- [接口定义快照](work/ksystem-protocol-schema.txt)用于查字段；后续升级要重新获取定义。

## 10. 参考材料与记录

- [HB200 手板样机使用文档](HB200手板2样机使用文档说明.pdf)
- [SOC 链路测试包](自研SOC链路测试V2.0.zip)，已解压到 `自研SOC链路测试/`
- [X1 操控系统开发部署指南](docs/reference/X1-操控系统开发部署指南.html)：已复制到项目便于交接；部分内容基于较早部署，启动流程以本机实际配置为准。
- [Host 桌面设置说明](work/official/ksystem-host/docs/table-setup.md)
- [Host 托管地址的部署说明](work/official/ksystem-host/docs/ci-deployment.md)
- [目标姿态预览计算脚本](work/pose-preview/render_home.py)：纯本地计算，不包含机器人连接或控制代码。

截至本次核对：App 与 Manipulation 同时运行；App 已认证连接，桌面服务可发现；机器人最近执行的是全身 home。文档中的运行状态是核对时的记录，不替代下次操作前的实时检查。
