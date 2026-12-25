# Riemann-RUA 27B × X1 手板 3

默认入口调用 H20 官方仓库的 HarnessEpisode，使用 [X1 Variant](prompt-draft/X1-system-prompt.md)。上游文件保持原样。旧版六工具循环已移到 archive。默认只预览首条动作。显式指定 --live 才允许写入手板 3 的 KSystem。

[官方源码 be85987](https://github.com/bl-wang1/Riemann-RUA/tree/be85987e8c27f063faabf23c9fd9efbf6927a1a5) · [官方部署文档](../../work/riemann-rua/repo/policy/Riemann-RUA/README.md) · [完整原始 System Prompt](Riemann-RUA-official-system-prompt.md) · [红叠蓝预览](http://127.0.0.1:8788/?run=task-20261224-205702-078753)

## 运行

```bash
cd /Users/zyh/knowin/x1/integration/x1_riemann
PY=../x1_roboapi/.venv/bin/python
# 仅当监控台未运行时，另开终端执行
"$PY" -Bu console.py
```

当前画面预览要求 X1 Control 的 8787 监看服务已连接，Mac 可通过 X1 Control 使用的 SSH 连接读取机器人头摄。运行前确认 H20 上已有 vLLM 服务，Mac 可以 SSH 登录 huoshanyun_h20。归档预览不访问机器人。

```bash
cd /Users/zyh/knowin/x1/integration/x1_riemann
PY=../x1_roboapi/.venv/bin/python
"$PY" -Bu run_task.py --snapshot ../../work/riemann-rua/task-20261224-202758-502653/7925611 'Stack the red block on top of the blue block.'
# 如需读取当前相机，可省略 --snapshot 和路径
"$PY" -Bu run_task.py 'Stack the red block on top of the blue block.'
```

## 连接与执行

在本目录执行下列命令检查连接。它会短暂打开 KSystem 的动作、取消两个会话，用官方 Kernel 请求刷新三摄、查询头摄深度并对照双臂位姿。检查结束即释放会话，全程没有运动指令。

```bash
../x1_roboapi/.venv/bin/python -Bu run_task.py --check-link
```

确认现场允许动作、其他控制暂停、有人能急停后，使用下列真机入口。它会直接执行模型输出，按任务创建会话。不要和 --snapshot 混用。

```bash
../x1_roboapi/.venv/bin/python -Bu run_task.py --live 'Stack the red block on top of the blue block.'
```

- H20 运行官方 AgentLoop。x1_live.py 经 SSH 请求 Mac 的 live_link.py 调用 KSystem。每次动作等回执后刷新真机图像、深度和状态，模型用 look 查看最新图片，用 wait 重新采样。原生回执保存在 Mac 的 events.jsonl，模型收到工具结果和实测状态。模型侧不会得到 KSystem Token。
- 使用 arm_only 并固定躯干，直线速度 0.25 m/s，角速度 0.785 rad/s。夹爪沿用控制器设置。home 和 park 返回本次开始时的末端姿态，按臂依次执行。未提供 swing 或 IK 预演。contact、gentle 不改控制器配置。夹爪实际宽度未标定。
- 运行终端按 Ctrl+C 结束本轮。有动作正在等待回执时，客户端通过独立通道尝试取消，失联时不能保证取消成功。只读监控台无法急停。中断后不会重发旧动作。
- [控制台](http://127.0.0.1:8788/)显示每轮官方 Python 代码、调用结果、模型响应中的 reasoning、生成速度与耗时。官方 deploy.yml 默认关闭流式返回，整轮响应到达后更新。当前画面模式独立录制三摄录像，2 fps，可加 --no-record。历史快照不生成伪录像。
- 原始结果放在 work/riemann-rua/task-*/official/。检查 model/attempt-*/request.raw.json、response.raw.json、cells.jsonl、result.json。verify_official.py 从实际请求核对提示词、工具名称、温度和输出预算，审计结果放在 audit.json。控制台的 System Prompt 和图片取自上传给模型的实际请求。不要向外公开现场画面或日志。
- 每次运行时，X1Observation 把官方原文和六个 *.x1.md 文件分别复制到本次运行的 prompts 目录。官方 harness/prompts.py 通过 variant='x1' 加载后者。x1-v4 以官方 be85987 的六节原文为基础，[查看逐行差异](prompt-draft/official-to-x1.diff)。v4 要求分清抓取对象和支撑物，用头摄深度测量两个物体和台面，在下降前和闭爪后检查腕摄，放稳抬离后调用 finish。这些是模型提示，执行时仍需确认模型是否遵循。目录名 prompt-draft 保留兼容原链接。任务卡注明当前采用快照或真机模式。原始 deploy.yml、AgentLoop、模型客户端、PythonRuntime、工具定义及历史管理均由上游提供。verify_official.py 按任务元数据分别核验 X1 和旧版 RoboDojo 提示词。
- 官方完整仿真评测须在安装 RoboDojo 与 XPolicyLab 的环境运行上游 eval.sh。官方仅提供 ARX X5 六轴关节动作。此处的 X1 输入适配调用上游 HarnessEpisode 和 RoboDojoSession 的接口，不会把 X5 的六关节轨迹发送给七轴 X1。没有运行完整仿真基准。

## 头摄深度

当前画面通过 observe_rgbd() 读取时间戳一致的头摄 RGB 和轴向深度。双腕图像和关节状态来自 8787，时间可能不同。请在静止时采样。每次保存的序号目录包含 head.npz，回放会核对 head_pair_timestamp_ns。没有匹配深度的旧快照沿用 RGB 估计，任务卡会标明来源。H20 接收深度数组和相机参数，模型仍看三路 RGB。

以下为 [红蓝积木快照核验](http://127.0.0.1:8788/?run=task-20261224-222958-019274) 使用的像素，其他画面需重新选点。

```python
p = robot.to_world('head', (285, 157))
print(p.xyz, p.source)
block = robot.measure(('head', (285, 157)))
print(block.center, block.top, block.notes)
```

- 默认头摄查询先扣除补边，再按像素中心映射到深度图，使用当帧内参和头部位姿反投影。黑边和缺测返回带说明的 Spot，xyz 为 None。显式 z= 仍与指定平面求交，pair= 仍用双视角三角测量。腕摄没有深度。
- measure 使用头摄掩码内有效世界 Z 的第 90 百分位估计可见顶面，复用官方 hull.single 计算占地、尺寸和夹取方向。支撑高度默认取桌面，堆叠、悬空或遮挡时需区分物体自身高度和距桌面的高度。无法得到有效高度或拟合失败时在 notes 中标明 RGB 估计。显式提供多视角掩码时保留官方多视角求解。
- 颜色相同的多个物体可能被文字匹配混淆。可用 robot.find('head', at=(u, v)) 确认掩码，或直接传入上例的像素目标。

## X1 硬件差异

x1_observation.py 保留左右手七个关节和实测末端，把图像等比缩放并补边至 640×480，同步变换相机内参。输入为 RGB，原始 448×252 画质不会因缩放而增加。x1_io.py 通过 CLEAN_ROBODOJO.on_table(0.760) 统一场景测量与像素投影所用的桌面高度。X1 提示词采用相同的固定估计值，Z 零点与 base_link 一致。桌面上方 30 mm 对应绝对 Z 为 0.790 m。未把 X5 的网格遮挡模型套到 X1。

模型坐标取右、前、上，转到 X1 base_link 为 (y,−x,z)。使用标称 EE。为适配上游 task_card 自动沿法兰推进 0.145 m，构造输入时逆移同样长度，避免重复偏置。这个换算不能替代桌面平面和真实指垫中心的标定。X1 没有使用 X5 的 IK。

run_task.py 使用 SSH 传输图像和反馈，官方运行时在 H20。预览模式在首次运动请求时结束。goto 的 grip 随位姿装入同一 XquatMoveReq 的 gpos，独立开合使用 SetGripperReq。预览不验证可达性和执行时序。旧路径实验见[坐标复盘](X1评测与坐标复盘.md)。

H20 已部署 X1 适配器和日志导出。若要在相同仓库重新安装外围文件，在 Mac 的本目录执行

```bash
scp -r prompt-draft x1_io.py x1_live.py official_events.py huoshanyun_h20:/Knowin/agent_team/mnt/data/zyh/Riemann-RUA/runs/x1/
```

## 检查和恢复服务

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

