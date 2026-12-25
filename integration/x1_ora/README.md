# X1 对接 Amazon FAR Ora 9B

## X1 实时控制台

打开 [Ora Playground](http://127.0.0.1:8770/?robot=X1)。头摄、左腕和右腕均来自 X1，点击可切换大图。打开页面不会发动作。**发送任务会直接控制双臂和夹爪，没有二次确认。** [frames.json](frames.json) 已将两爪开合轴对齐至 YAM 抓取 X 轴。轴向正负取自历史腕摄画面，尚未在实机独立复测。工作台和抓取点的位置偏移暂置零。现场使用前请先标定，确认净空、急停可用，停止其他控制任务。

- 在官方输入框输入任务，点击三角形 **Start**。气泡形 **Send** 用于发消息。Ora 会在同一会话内自动取图、推理、执行下一块。**Pause** 暂停后续推理和下发，KSystem 可能仍在执行当前轨迹。需要立即停止时用现场急停。不要把关闭页面或网络断开当作停止，官方中继支持断线重连。
- 大图上方的 **X1 回执** 每 600 ms 读取一次本机执行记录。点击展开最近最多 80 条，时间和编号对应 X1 的动作回执，可能跨任务。橙色提示会同步输出到浏览器控制台。IK 不可达显示规划的位置与姿态误差，已执行但有偏差的轨迹按臂显示残差。有些回执没有相应数值。回执显示与任务循环独立，关闭列表或日志读取失败都不干预控制。如果更换 Robot Client 日志目录，启动界面时把 `X1_EXECUTION_LOG` 指向对应的 `execution.jsonl`。
- X1 从当前姿态开始。原生 YAM 的 Home、零位和重力补偿没有映射到 X1。全身复位用 KSystem Host。要单独看模型输出可用下方的 `bridge.py` 命令行预览。
- 官方 [ModelSession](../../work/ora-20261216/upstream/ora/playground/static/protocol.js)、[Pilot](../../work/ora-20261216/upstream/ora/playground/server.py) 和 [StationServer](../../work/ora-20261216/upstream/ora/playground/station_server.py) 管理开始、暂停、文本回合、逐块调度和结束。使用官方 real 预设。KSystem 当前接口在轨迹完成后回执，走官方串行取图分支，未实现边执行边推理的流水线。相机与关节没有硬件同步。
- [X1Station](operator_session.py) 提供观测和动作转换。每块 5×20 的相对运动按取图时的实测点转换。KSystem 负责 IK 与规划，躯干固定。适配器不设任务块数、逐块确认、额外位姿偏差阈值或动作重放策略。一次性观测标识用于防止旧请求重放。X1 通用连接、空闲、传感器和原生保护仍生效。当 KSystem 在规划阶段拒绝目标，且 Robot Client 回执为 `interrupted`、`target_unreachable`、`executed_steps=0` 且没有额外错误时，站点原样返回这一回执作为 `exec_metrics`。官方 Pilot 会取新观测继续推理，适配器不重放旧块、不标记成功。若模型反复预测不可达目标，循环可能没有实际进展，可用 Pause 暂停。其他拒绝、保护、取消或执行结果不明仍交给官方错误处理。
- 读取 `GET /v1/ora/observation` 时报告的相机时间差、缺帧、画面过期或控制器状态暂时过期这几类 409 会重取。每隔 100 ms 重新请求一次整组画面与关节数据，等待预算按官方 Pilot 首次取图的 15 秒设置。恢复后用新观测继续，持续异常仍会上报。不会重发动作请求，暂停由原版 Pilot 处理。
- 提交 `POST /v1/actions` 或最终发送前遇到上述观测问题时，仅对带有效一次性标识的 Ora 请求，在明确没有下发、没有被 Stop 撤销时返回 `interrupted / observation_unavailable / executed_steps=0` 并记录原因。最终发送前撤回还需要下游确认未执行。Pilot 在同一任务中取新观测、重新推理，旧目标不会重新提交。适配器没有做图像场景相似度猜测，也没有修改 KSystem 的容差。若反复错帧，任务可能暂时没有动作进展。
- [时序映射](../x1_roboapi/ora_anchor.py) 用 5/30 秒作首帧前瞻，其余各为 1/30 秒。播放速度按界面设置缩放段时长与现有 X1 速度参数，1 倍时为 0.02 m/s、0.15 rad/s，实际时长由 KSystem 规划决定。不能保证 30 Hz 实时节拍。

**重启方式**　模型、18766 和 SSH 转发就绪后，从本机 `integration/x1_ora` 运行 `.venv/bin/python playground_view.py`。现有界面进程使用 tmux 会话 `x1-ora-view`，本机 Robot Client 使用 `x1-roboapi-adapter`。执行记录由后者写入启动参数所指的日志目录，当前为 [execution](../../work/roboapi-eval-20261215/execution/)。旧版单块预览保留在 work/ora-runs 下。

## 录制一次实验

在 [本机 Ora 控制台](http://127.0.0.1:8770/?robot=X1) 的大图上方点 **录制 · 5 FPS**，等红色计时出现后再开始任务。录制独立于任务，暂停、等待、重试均保留在同一段里。结束时点 **停止录制**，看到“已保存”后点 **复制目录**，可在 Finder 的“前往文件夹”中粘贴。录制按钮不触发 Start、Pause、Home 或真机运动。录制由本机服务执行，刷新或关闭标签页不会停止录制，请手动停止。只记录发起录制的标签页收到的模型事件。

每次手动录制都在 [work/ora-recordings](../../work/ora-recordings/) 新建一个时间戳目录。录制依赖本机 FFmpeg 和 libx264。

| 文件 | 内容 |
| --- | --- |
| `review.mp4` | 1920×1080、5 FPS。上排从左到右是左腕、头摄、右腕，裁剪与 Ora 输入一致。下方展示最近动作块的五步相对位移、旋转向量、闭合比例、执行回执及左右臂实测 TCP。右侧滚动显示 Ora 返回的文本。 |
| `transcript.txt` | 任务指令和录制期间收到的完整 Ora 文本，按轮次整理。 |
| `events.jsonl` | 按收到时间记录输入、路由、文本增量、动作块、执行回执及错误。动作原始数组为 5×20，每行先左后右，每臂依次为三维位移（米）、六维旋转和闭合比例。动作已输出不代表已执行。 |
| `frames.jsonl` | MP4 每帧一行，包含录像相对秒数、相机序号和时间、传感器序号、左右臂 `ee_xquat_in_base`（米和 XYZW 四元数）、夹爪读数和截至本帧的事件索引 `last_event`。 |
| `metadata.json` | 开始时间、录制时长、帧率、帧数和缺数据帧数。 |

录像按本机单调时钟每 200 ms 生成一帧。同一时段的多个模型事件都会写入事件文件，视频展示该时段末的最新状态。只读请求 `/v1/observation` 和 `/v1/diagnostics`，两者独立采样，未做硬件同步。相机或遥测不可用时视频会显示缺失，逐帧文件保留错误。需要核对具体时序时请对照传感器序号和各自的时间戳。录制时请留意本机磁盘空间，编码异常见同目录的 `encoder.log`。

[离线排版示例](../../work/ora-20261216/recording-demo/20261216-233735-501779/review.mp4) 使用历史静态三视图、同一时刻的实测位姿和离线预测，右侧为示例文字。该示例没有执行动作。

## 权重和来源

H20 主机 `huoshanyun_h20`，独立目录 `/Knowin/agent_team/mnt/data/zyh/rua_gym/checkpoints/Ora-BF16`。主模型 [Amazon-FAR/Ora-BF16](https://huggingface.co/Amazon-FAR/Ora-BF16/tree/88b958391af7f29bcbbd166727d104d45391b713)，Qwen3.5-9B 微调，BF16，Apache-2.0。完整快照 14 个文件共 19,004,759,175 字节，包含单个 18,882,890,968 字节的模型文件、动作分词器、归一化统计、语言分词器、图像预处理和配置。首轮使用单主模型，不依赖 DFlash2。官方另有 FP8 和 NVFP4 版本，见[权重合集](https://huggingface.co/collections/Amazon-FAR/ora)和[元数据](../../work/ora-20261216/models.json)。

本地使用 [Amazon-FAR/Ora 源码 a5a61e6](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da)。已解压至 `work/ora-20261216/upstream`，可用环境变量 `ORA_SOURCE` 指向同版本的其他检出路径。H20 使用原版 [serving/sglang/run.sh](../../work/ora-20261216/upstream/serving/sglang/run.sh) 与 [serve.py](../../work/ora-20261216/upstream/serving/sglang/serve.py)，运行 SGLang 引擎和 Ora 流式补丁。启动参数见 [serve_sglang.sh](serve_sglang.sh)。当前配置使用 GPU 1、BF16、两个并发会话、每会话 65,536 token，预填充使用 breakable CUDA Graph。X1 仍经本地 Station 对接 KSystem，无需启动 YAM 关节控制服务。

H20 的 `ora-x1/build-native.sh` 使用官方冻结锁文件的镜像副本和原始 SHA256。构建 SGLang 时复用同一环境的 Torch 2.14.1+cu130，避免隔离构建再次下载。SGLang 版本为 `0.5.23+miles.de700e69`。上游 `apply_patch.py` 与 `validate_serving_runtime(audit_files=True)` 均已通过，见 H20 的 `logs/build-native.log`。旧 [hf_preview.py](hf_preview.py) 仅保留用于复现旧实验。

## 坐标复核

在本目录运行 `.venv/bin/python audit_frames.py`，只读历史数据。见[复核结果](../../work/ora-20261216/frames-aligned.json)。[原版状态编码](../../work/ora-20261216/upstream/ora/robot/yamctl.py#L482) 使用抓取点 `grasp_site`。根据 [YAM Box 模型](../../work/ora-20261216/upstream/serving/sglang/omni_yam/data/mujoco/yam/yam_box_visual.xml#L140)，两爪的开合轴平行于抓取 X，腕摄画面向右对应正 X。[X1 模型](../../work/ksystem-offline-ik/input/model/urdf/robot.urdf) 的开合轴平行于 EE 的 Y。右爪的镜像关节已计入，两侧均与控制器碰撞模型的固定变换一致。

在[双臂朝前的历史姿态](../../work/calibration-positioning/flex-final-readback.json)下，单位变换使抓取 X 近似朝下。结合[左腕](../../work/calibration-positioning/camera_left-ready.jpg)与[右腕](../../work/calibration-positioning/camera_right-ready.jpg)的朝向，[现用配置](frames.json)取抓取轴为 (−EE Y, EE X, EE Z)，即两侧工具绕本地 Z 转 −90°。此时抓取 X 近似朝右。轴向正负仍需实测确认。X1 工作区原点、桌面高度和夹指中心相对 EE 的平移量也未独立标定。YAM 的 134.7 mm 是其自身的连杆到抓取点距离，不能直接加到 X1 末端。

用两个历史姿态、正反向 1 cm 位移、旋转与保存的 5×20 模型输出，重建 KSystem 请求里的两臂位姿，再变回基座。相对预期的最大误差低于 1e-9 mm 和 1e-9°，只反映软件换算精度。[上次方向实测](../../work/roboapi-recal-20261214-1515/README.md)支持 +X 前、+Y 左、+Z 上。世界方向相同且工具平移为零时，固定的工具旋转 C 在解码同一相对动作时抵消，ΔR · R₀ · C · C⁻¹ = ΔR · R₀。改变编码的姿态会改变模型看到的状态，不应把输出 XYZ 一并转 90°。控制台启动时读取 frames.json 并将实际变换写入日志 X1_FRAMES。要离线重现旧配置，可用 `--frames frames.identity.json`。

## 工作台标定方案（尚未执行）

[YAM Box 的 play_table](../../work/ora-20261216/upstream/serving/sglang/omni_yam/data/mujoco/yam/yam_box_visual.xml#L306) 盒体中心为 (0.600, 0, 0.775) m，半厚 0.005 m，上表面中心 W 为 (0.600, 0, 0.780) m。建议将 X1 双臂共用的操作区中心映射到 W。这是一种跨本体对齐约定，W 与模型世界原点不同。若已知实际训练场景的对应标记，应优先使用同名标记。

1. 固定机器人底座、躯干和桌子。先确定测量用探针尖端相对右 EE 的偏移，记录指尖到抓取中心的独立偏移。探针偏移只用于测点。不能直接把接触时 EE 的位置当作桌面位置。
2. 在双臂可达的操作区贴三个标记。A 取中心，B 从 A 向机器人前方远离机器人约 20 cm，C 从 A 向机器人左侧约 20 cm。另留 D 在矩形对角作独立验证。记录实际标记间距。
3. 真机取点需单独确认。建议用右臂示教，左臂保持不动。用同一探针尖端对准各标记，读取 KSystem 的 EE 基座位姿并补偿尖端偏移，得到 A、B、C 的基座坐标。用多点重复测量检查一致性。
4. 以 B−A 的单位向量定义 x，归一化 x × (C−A) 得 z，检查 z 朝上，取 y = z × x。令 F 的列为 x、y、z。写入 world_from_base 的旋转应为 Fᵀ，平移为 W−FᵀA，位姿采用米和 XYZW 四元数。仅测桌面高度时，只能更新高度偏移。
5. 在离线预览中比较 D 的变换结果和量尺读数，再用左侧独立校准的探针复核公共点。分别报告高度和水平误差后再启用。相机外参、左右 TCP 与桌面变换需分别验证。移动底座或桌子后需重测。

## 本机离线验证

在 X1 项目根目录运行。独立 Python 3.12 环境已建好。重建时在下面的目录运行 `uv venv --python 3.12 .venv` 和 `uv pip install --python .venv/bin/python -r requirements.txt`。

```bash
cd integration/x1_ora
.venv/bin/python -m unittest -v test_bridge test_operator
.venv/bin/python bridge.py --out "../../work/ora-20261216/input-$(date +%s)"
```

默认样本为 12 月 14 日的 X1 双爪可见位，采用同一控制器启动标识与传感器序号配对的 `samples.json` 和 `observation.json`。输出目录必须是新目录。已有[预处理样本](../../work/ora-20261216/input-preview/input.json)与[头摄](../../work/ora-20261216/input-preview/ego.jpg)、[左腕](../../work/ora-20261216/input-preview/left.jpg)、[右腕](../../work/ora-20261216/input-preview/right.jpg)。使用 `--live` 时只从本机 18766 的 GET 接口取一次配对观测。历史图片没有硬件同步保证。

`test_official_server` 用官方 StreamingInferenceServer 和模拟推理后端完成文本回合、重发相同观测、接收五帧动作、生成轨迹预览和 JSON Schema 校验。左臂最后一帧相对起点前进 1 cm，右臂保持，末帧左爪闭合。另两项覆盖旋转顺序、非零 TCP 偏置、无效 Rot6D。测试没有加载真实 9B 权重，不能据此判断任务成功率或延迟。

## H20 多轮推理验证

2026-12-16，端口 18372 的官方 SGLang 已通过启动预热。H20 环境需要在启动前设置 `NVIDIA_TF32_OVERRIDE=0`。在默认 CPU 数学库下，相同 FSQ 暖机 token 的 CPU 与 GPU 解码最大差值由 4.05e-5 降到 5.96e-8，满足上游的 1e-5 自检。主模型仍使用 BF16。未修改上游检查或动作解码。

[原生 SGLang 联调](../../work/ora-20261216/native-sglang-test.json) 用真实权重和模拟 KSystem 连续执行 4 块，服务端单块中位数约 200 ms，含网络和模拟站点为 417 ms。旧服务同口径为 481 ms、596 ms。样本很小且链路延迟会变，无法保证实机 30 Hz。[双会话对照](../../work/ora-20261216/sglang-offline-ab.json) 对同一组三路历史图像和同一条蓝杯指令并行推理 3 轮，每次两种坐标各一个独立会话。6 次都收到 5×20 动作，反向重建最大角误差约 0.0000021°。两种输入下左爪首块末帧向前位移分别为 66、39、44 mm 和 67、81、95 mm。使用原版采样，未配对随机种子，未执行实物抓取，不能据此判断哪组更准。

以下历史记录来自旧 Transformers 后端。2026-12-16 在旧端口 18371 上，用真实 9B 权重、历史画面和模拟 KSystem 联调。官方 Pilot 和 StationServer 连续收到 4 块并通过本机 HTTP 接口逐块确认。第四块完成后模拟浏览器发送原生暂停，详见[联调记录](../../work/ora-20261216/native-pilot-test.json)。该测试更新传感器和相机序号，画面内容固定，未模拟物理反馈，未实测真机连续抓取或停止。

### 用历史数据复现

服务与隧道已启动时，只需从本机项目根目录执行下列命令。下方命令行工具只取首块，连续运行请用控制台。终端显示“preview only”表示完成本地预览。未指定 `--port` 时只生成模型输入。

```bash
cd integration/x1_ora
.venv/bin/python bridge.py --port 18372 --task "Pick up the blue cup." \
    --out "../../work/ora-20261216/preview-$(date +%s)"
```

模型按官方 real 预设采样，先生成文本回合，再用同一观测和历史上下文选择动作、文本或任务结束。服务在会话内保留递归状态及文本回合的注意力缓存，每块动作结束后回收该动作回合的注意力缓存。下述命令行预览不保存文本内容。每轮的 `response.json` 保存模型标识和耗时，`actions.json` 保存解码后的连续动作，`preview.json` 保存 KSystem 请求预览。若模型直接报告结束则没有轨迹。

| 旧 Transformers 样本 | 首次发观测到收到动作 | 服务端动作回合 | 左臂末帧位移 | 右臂末帧位移 |
|---|---:|---:|---:|---:|
| [首次](../../work/ora-20261216/hf-cup/response.json) | 9.16 s | 868 ms | 77.2 mm | 3.8 mm |
| [再次](../../work/ora-20261216/hf-cup-warm/response.json) | 5.59 s | 723 ms | 75.4 mm | 1.9 mm |

两次均使用同一张[历史头摄](../../work/ora-20261216/hf-cup-warm/ego.jpg)、双腕图和实测状态。两次都收到 5×20 的有限数值，已生成通过本地协议校验的[请求预览](../../work/ora-20261216/hf-cup-warm/preview.json)。GPU 1 在第二次返回后占用 19,501 MiB。两个样本都包含开场文本回合，不能据此推断持续推理速度。动作回合本身也超过[官方站点](../../work/ora-20261216/upstream/docs/real-alignment.md)在 1 倍速时给后续动作块的 133 ms 交付预算。首帧相对观测已有约 4.5–4.8 cm 位移，需要先对齐首块的时间偏移和 X1 坐标。未执行 IK 或抓取。

### 恢复服务

在 H20 上检查专用进程和日志。仅在该服务已退出且端口空闲时运行启动命令。脚本参数依次指定物理 GPU 编号和端口，改用 GPU 0 时将 `1 18372` 换成 `0 18372`。同一端口只启动一份。

```bash
cd /Knowin/agent_team/mnt/data/zyh/ora-x1
tmux has-session -t zyh-ora-sglang
tail -n 8 logs/sglang.log
# 仅在需要启动时执行
tmux new-session -d -s zyh-ora-sglang -c "$PWD" 'bash serve_sglang.sh 1 18372 >logs/sglang.log 2>&1'
```

在 Mac 上检查 `lsof -nP -iTCP:18372 -sTCP:LISTEN`。若隧道已断开，在 Mac 另开终端运行以下命令。

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:18372:127.0.0.1:18372 huoshanyun_h20
```

不用时，在 H20 上用 `tmux send-keys -t zyh-ora-sglang C-c` 停止该推理进程，释放显存。RUA-Gym 可复用权重和流式推理服务，环境的 move、grasp 等工具调用仍需映射为对应的连续动作接口。

## 预览的含义

- [模型协议 v6](https://github.com/amazon-far/Ora/blob/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da/ora/robot/protocol.py) 走 MsgPack/WebSocket。real 预设按头、左腕、右腕发送质量 85 的 JPEG。头摄按 1280×720 画布从 (160,180) 裁出 960×540，两腕为 640×360。历史图像已缩小至 640×360，放大无法恢复细节。取景仍需和 YAM 对齐。
- 每臂 10 维为 XYZ 米、旋转矩阵前两列、闭合度。使用实测 EE，经 `frames.json` 指定的两个刚体变换映射到 Ora 世界的抓取点。位姿格式为米和 XYZW。闭合度 = 1 − X1 开度百分比 / 100。预览沿用现有 X1 二值夹爪配置，保留原始连续预测。
- [官方解码](https://github.com/amazon-far/Ora/blob/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da/ora/robot/controllers.py)对整块共用同一实测起点。每行位置按 p₀ + Δp，姿态按 ΔR × R₀。逆变换回 X1，再复用 task_plan.build_preview 转至 arm_base_link。维持 arm_only，IK 由 KSystem 负责。没有调用 YAM IK。
- [真实站点](https://github.com/amazon-far/Ora/blob/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da/docs/real-alignment.md) 每 5 帧约 167 ms。动作配置中起始偏移为 5 帧，后续闭环需对齐在途动作，测量取图、网络、推理与规划延迟。单次预览无法验证时序。
- 在 12 月 14 日历史样本上，旧配置左臂 Rot6D 的 3 个分量在[官方统计](../../work/ora-20261216/norm_stats.json)的 1%–99% 分位区间之外。对齐后 20 维状态均落入各自的区间。这只说明该样本更接近训练分布，仍需独立验证实际标定精度。
