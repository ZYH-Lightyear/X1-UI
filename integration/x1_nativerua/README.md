# NativeRUA-9B-RoboDojo × X1 手板 3

[官方代码](https://github.com/WZDTHU/NativeRUA/tree/f312c495556b435a68de48949a8e689631d53d8e) · [BF16 权重](https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboDojo/tree/596326ad2dbe179c24dcd9b832c58cea1c40ebab)

## 服务

H20 上的项目目录为 `/mnt/data/zyh/NativeRUA`。源码在 `upstream`，权重在 `checkpoints/NativeRUA-9B-RoboDojo`，启动脚本、权重清单和日志在 `runs/x1`。使用 GPU 0、单并发、BF16，最大上下文 65536。与 Riemann 共用 Python 环境，进程、端口和模型分开。模型名是 `NativeRUA-9B-RoboDojo`。

本机检查隧道和服务。若隧道已通，直接使用现有连接。

```bash
curl -fsS http://127.0.0.1:18381/v1/models
# 仅在隧道未启动时，另开终端运行
bash integration/x1_nativerua/tunnel.sh
```

服务已停止时，在 H20 运行以下命令。权重丢失可先执行 `bash runs/x1/h20.sh download`。校验使用与下载版本对应的 Hugging Face 文件清单 `runs/x1/meta.json`。

```bash
cd /mnt/data/zyh/NativeRUA
bash runs/x1/h20.sh verify
tmux new-session -d -s zyh-native-serve -c "$PWD" 'bash runs/x1/h20.sh serve >runs/x1/server.log 2>&1'
tail -f runs/x1/server.log
```

## X1 接入官方真机运行时

入口为 [x1_backend.py](x1_backend.py)，使用官方 [Tianji Robot Adapter](https://github.com/WZDTHU/NativeRUA/tree/f312c495556b435a68de48949a8e689631d53d8e/src/nativerua/adapters/tianji_robot) 的 BimanualHostRuntime、QwenVLLMClient、run_episode，后端替换为 X1。当前服务加载 RoboDojo 9B 权重。没有使用之前的六工具提示词或颜色候选脚本。

在项目根目录执行下列命令，需 X1 Control 的 8787 监看服务和 18381 推理隧道在线。默认只读。显式传入 `--live` 会开启真机执行，此路径尚未实动验证。

```bash
integration/x1_roboapi/.venv/bin/python -B integration/x1_nativerua/x1_backend.py 'Inspect the three camera views and describe the tabletop. Do not move.'
```

- `capture_raw` 读取三路矫正 RGB、双臂关节角、EE 位姿、开度和抓取状态，使用 robot-311-hq 标定，统一在 X1 的 base_link 下表达。三轴为前、左、上。TCP 采用 KSystem 标称 EE。图像时刻按各路帧龄估计。夹爪宽度按上游缺少实测值时的 80 mm × 开度估算，只用于观测。没有引入深度图。
- `execute_command` 将目标位姿转到 arm_base_link，复用 KSystem 半速直线移动、夹爪开度和单臂 Home 请求。多段路径逐点提交。KSystem 原始结果映射至官方回执状态，保留原生工具和运行时逻辑。
- 当前接口没有提供等价的只规划 IK 和 Tianji 关节力矩接触探测。这两种请求返回不支持，不会把本地组包当成可达性验证。没有将 M6 的关节力矩保护移植到 X1。

## 早期离线实验（不参与上述运行时）

以下为历史对照，依赖当时的 x1_riemann 六工具入口。该入口已归档。

## 在 Mac 回放红叠蓝

在 X1 项目根目录执行。输入来自 `work/riemann-rua/task-20261224-202758-502653`，不连接真机。输出为 JSONL，可重定向到文件。首次回放需本机保留官方源码，默认读取 `work/native-rua/upstream`，也可传入 `--upstream 路径`。

```bash
py=integration/x1_roboapi/.venv/bin/python
d=integration/x1_nativerua
"$py" -B "$d/replay.py" --mode official 7925611
"$py" -B "$d/locate.py"
"$py" -B "$d/locate.py" --grid
"$py" -B "$d/replay.py" 7925611 7999786 8044233
```

- `official` 取上游六段 RoboDojo 提示词、python 和 finish 两个工具定义，配 X1 三路 RGB 和起始姿态，只对首轮生成的代码做语法解析。上游假定相机为 640×480、桌面 z=0.765 m。实拍输入是 448×252，不能把 RoboDojo 场景参数当成本机标定。
- `locate` 仅给头摄 RGB，比较原图和带网格图。红蓝色区质心只在推理后计算偏差，深度也只用于事后核对。像素偏差不等同于机械臂抓取误差。
- `x1` 使用现有 X1 结构化工具、颜色区域提示、头摄深度和双腕 RGB。复用每帧之前的原始观测回执，最多保留 12 对。只处理读取和测量，到首个动作请求就输出预览。默认每帧至多 6 轮，可用 `--turns` 调整离线回放长度。
- 三帧分别为任务开始、闭爪未夹住、重新张爪并回到抓取点。每帧独立回放，后两帧来自 27B 实验历史，不能据此计算 9B 的真机任务成功率。

## 对照实验

```bash
# 同一套定位题切换到已运行的 27B
"$py" -B "$d/locate.py" --baseline
"$py" -B "$d/locate.py" --baseline --grid
# 9B 附带候选区域信息，仍输出像素
"$py" -B "$d/locate.py" --grid --hints
# 9B 只选候选区域编号，客户端读取对应质心和深度
"$py" -B "$d/select_regions.py"
"$py" -B "$d/select_regions.py" --all-shuffled
# 放宽离线轮数观察重复调用
"$py" -B "$d/replay.py" --turns 14 7925611
```

候选区域由现有 X1 客户端根据颜色饱和度提取。每个选项含编号、质心、包围框和 RGB 中位数。打乱测试用帧号作为随机种子，每帧重新编号。该测试只检查选物，未更改真机控制流程。
