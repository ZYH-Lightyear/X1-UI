# X1 上试跑 PEAR，模型部署到 huoshanyun_h20

2026-12-15 · 调研与离线验证 · [现有桥接代码](../integration/x1_pear/x1.py) · [准备好的三路样本](../work/pear-h20-preview-20261215/README.md)

**建议先用一张分配好的 H20-3e 跑 BF16 原版 PEAR，通过 SSH 在 Mac 上用历史画面做单步推理。** 首轮不启用 DFlash2、NVFP4、Blackwell 专用内核或多卡并行。此方案根据源码与硬件推导，尚未在 H20 加载模型。没有下载权重、安装包、传输机器人画面或操作 X1。

## 1. 分工和版本

- [MIT Han Lab PEAR](https://github.com/mit-han-lab/pear/tree/a27625030169fc96ed2db57511c83bc5d30833b3) 包含训练、推理服务和本地机器人程序。首轮只需推理，暂不装训练、仿真、YAM 电机驱动或 cuRobo。相比 12 月 10 日的调研提交，12 月 14 日的更新主要涉及 Blackwell 部署，官方真机仍为 YAM、SO-101。
- [最终模型](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR/tree/65176e435e5fa80a059ebfafaf8215e6ad00a83e) 为 `mit-han-lab/Qwen3.8-27B-PEAR`。[索引](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR/blob/65176e435e5fa80a059ebfafaf8215e6ad00a83e/model.safetensors.index.json) 记录两片权重共 55,634,921,920 字节，约 51.8 GiB，另需视觉编码、KV 缓存、激活与工作区。模型名为 Qwen3.8，[配置](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR/blob/65176e435e5fa80a059ebfafaf8215e6ad00a83e/config.json) 实际声明 `Qwen3_5ForConditionalGeneration`，在 [vLLM 多模态模型列表](https://docs.vllm.ai/en/latest/models/supported_models/) 内。
- [官方单卡脚本](https://github.com/mit-han-lab/pear/blob/a27625030169fc96ed2db57511c83bc5d30833b3/examples/models/qwen3_8_27b_pear/deploy/run_server.sh) 需要 draft，提供 GB300、RTX PRO 6000、RTX 5090 配方。[服务实现](https://github.com/mit-han-lab/pear/blob/a27625030169fc96ed2db57511c83bc5d30833b3/pear/deploy/server/main.py) 允许关闭专用内核和推测解码。因此本次用普通 vLLM 模拟其 OpenAI 兼容接口，沿用 [BF16、qwen3 解析器与采样配置](https://github.com/mit-han-lab/pear/blob/a27625030169fc96ed2db57511c83bc5d30833b3/pear/models/qwen3_5/deploy.yaml)。H20 性能和正确性需单测，不能套用 GB300 速度。
- H20 只接收任务、三路 RGB 和整理后的状态，返回下一步动作。Mac 负责采集、坐标转换、记录和执行反馈。X1 保留 KSystem App 和 Manipulation，使用现成 IK、规划和控制器。H20 无需访问机器人网段或持有机器人密钥。RoboAPI 控制台的模型接口、动作块和标定协议与 PEAR 不同，不直接换 base URL。

## 2. H20 实测

| 检查项 | 结果和决策 |
|---|---|
| GPU | 8 × NVIDIA H20-3e，每卡 143771 MiB，约 140.4 GiB。两次采样之间 2 号卡空闲显存从约 124 降到 89 GiB，后一次 8 卡利用率均为 100%。先分配一张卡。空闲显存不代表可独占。 |
| CUDA | x86_64，glibc 2.39，内核驱动 535.216.03，实际用户态库来自 CUDA 13.0 compat 580.126.20，cuDriverGetVersion 为 13000，nvcc 13.0。[NVIDIA 兼容表](https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html) 支持这条路径。尚未测试 PyTorch 内核和 vLLM 载入。 |
| 存储 | 根盘和 /tmp 所在分区仅余 9.8 GiB。用户共享路径所在卷剩约 2.2 TiB，使用率 99%。确认个人配额，建议预留约 120 GiB 含环境、缓存和临时空间。 |
| 网络 | H20 能请求两个权重分片的 HEAD，均返回 200。PyPI 首次短超时，复查版本元数据、PyTorch cu130、GitHub 均返回 200。未验证长时间下载和实际吞吐。 |

## 3. H20 端命令草案

以下仅供获得资源后执行。使用独立目录，不修改现有环境。先用 `ssh huoshanyun_h20` 登录，在 Bash 下按顺序运行。按 [官方版本](https://github.com/mit-han-lab/pear/blob/a27625030169fc96ed2db57511c83bc5d30833b3/scripts/install/versions.env) 和 [服务依赖](https://github.com/mit-han-lab/pear/blob/a27625030169fc96ed2db57511c83bc5d30833b3/scripts/install/server/constraints.txt) 固定关键包，下列为 [vLLM 单独安装](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) 的实验配方，未复刻整套官方构建环境。

```bash
umask 077
export P=/Knowin/agent_team/mnt/data/zyh/pear-x1
mkdir -p "$P"/{tmp,hf,cache,uv,python,models,logs}
export TMPDIR="$P/tmp" HF_HOME="$P/hf" XDG_CACHE_HOME="$P/cache"
export UV_CACHE_DIR="$P/uv" UV_PYTHON_INSTALL_DIR="$P/python"
export TRITON_CACHE_DIR="$P/cache/triton" TORCHINDUCTOR_CACHE_DIR="$P/cache/inductor"
export MODEL="$P/models/Qwen3.8-27B-PEAR"
python3 -m venv "$P/tools"
"$P/tools/bin/python" -m pip install --no-cache-dir uv==0.12.24
UV="$P/tools/bin/uv"
"$UV" venv --python 3.12.15 "$P/serve"
"$UV" pip install --python "$P/serve/bin/python" --torch-backend=cu130 \
  'vllm==0.28.0' 'torch==2.13.0+cu130' 'transformers==5.10.4' 'huggingface-hub==1.31.0'
"$UV" pip check --python "$P/serve/bin/python"
"$P/serve/bin/hf" download mit-han-lab/Qwen3.8-27B-PEAR \
  --revision 65176e435e5fa80a059ebfafaf8215e6ad00a83e --local-dir "$MODEL"
```

拿到卡号后手动设置 `PEAR_GPU`，不要盲选 0、2 或覆盖调度器的 GPU 隔离。以下适用于本次看到的未设置 CUDA_VISIBLE_DEVICES 的直接 SSH 环境。先检查端口与 GPU。若共享机已有服务，另选端口并同步修改隧道。只用单序列、三图、65536 上下文，给现有客户端的 32768 输出预算留空间。0.70 对应约 98 GiB 显存预算，适用于分配后的空卡，实际使用量需看启动日志。

```bash
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
ss -ltn | grep ':18080 ' || true
export CUDA_VISIBLE_DEVICES="${PEAR_GPU:?请先指定已分配的 GPU 编号}"
"$P/serve/bin/python" -c 'import torch, vllm; print(vllm.__version__, torch.__version__, torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())'
"$P/serve/bin/vllm" serve "$MODEL" --served-model-name qwen3_8_27b \
  --host 127.0.0.1 --port 18080 --tensor-parallel-size 1 \
  --dtype bfloat16 --reasoning-parser qwen3 \
  --max-model-len 65536 --max-num-seqs 1 --gpu-memory-utilization 0.70 \
  --limit-mm-per-prompt '{"image":3}' \
  --override-generation-config '{"temperature":1.0,"top_k":-1,"top_p":0.95,"repetition_penalty":1.0}'
```

共享主机上的 loopback 仍可能被同机用户访问。真实图片进入服务前建议在启动前通过私密环境设置 vLLM 的 `VLLM_API_KEY`，并通过私密方式在本机设置同值的 `PEAR_API_KEY`，不要把凭据写进项目。只在模型服务端处理 PEAR 的凭据，不能复用 RoboAPI 或 KSystem 密钥。

## 4. Mac 端单次验证

终端 A 仅转发模型端口。

```bash
ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:18081:127.0.0.1:18080 huoshanyun_h20
```

终端 B 使用 12 月 14 日的双爪、蓝杯画面。三路原图与状态按传感器序号 3590573 匹配，软件对齐，采集总时长未知。只复制模型所需信息，不含机器人凭据。执行 infer 会向 H20 发送这些图像和状态，不连接 X1。

```bash
cd /Users/zyh/knowin/x1
export PEAR_BASE_URL=http://127.0.0.1:18081/v1 PEAR_MODEL=qwen3_8_27b
export NO_PROXY=127.0.0.1,localhost
curl -fsS -H "Authorization: Bearer ${PEAR_API_KEY:-EMPTY}" "$PEAR_BASE_URL/models"
OBS=$(mktemp -d)
cp -R work/pear-h20-preview-20261215/. "$OBS/"
time python3 -B integration/x1_pear/x1.py infer --observation-dir "$OBS" \
  --provider pear --effort xhigh --task 'Observe the scene. Hold both arms and both grippers still. Return an all-zero action.'
cat "$OBS/action.json" "$OBS/model-meta.json"
```

先确认模型名匹配，三张图能解码、返回未截断、动作有两臂各六项和双爪各一项，且全为零。这只能验证指令与格式。下一次换一个新的临时副本，尝试 `Reach toward the blue cup with the nearer gripper. Return only the next action.`，核对相机左右、目标方向和数量级。记录推理时间、token 用量及合法动作率。历史动作文件永远不转发给实际控制器。当前客户端超时为 240 秒，必要时先区分网络、排队、预填充和生成耗时。

## 5. 上真机前的具体差距

| 项目 | 现状和建议 |
|---|---|
| 观测链路 | [旧脚本](../integration/x1_pear/x1.py) 每步采集前后各请求一次状态，执行时再建一次连接。[远端代码](../integration/x1_pear/remote.py) 每次都新建 Native。按 25 个完整执行步估算为 75 次会话申请。之前控制器上限为 64，实际还受空闲超时和其它客户端影响。复用 [已有长连接设计](../integration/x1_roboapi/transport.py)，保持独立停止通道。 |
| 采集速度 | [12 月 10 日的 RGB-D 样本](../work/x1-integration-check-20261210/validation.json) 单次采集窗口 11.40 秒。PEAR 模型只看 RGB 和状态，建议复用现有三路 RGB 流，将深度保留给离线几何验证。模型延迟与拍摄耗时分开计。 |
| 坐标和姿态 | [官方 YAM 提示](../integration/x1_pear/prompts/pear-upstream-yam.md) 以双臂基座中点为原点，规定了夹爪初始方向。X1 使用 base_link 实测 EE。昨天候选位的左、右 EE 高度分别约为 99.6、99.8 cm，这是基座坐标。先确认夹爪作用点及轴向，避免对 KSystem EE 再套一次 RoboAPI 法兰变换。保留 KSystem IK，首次对比固定躯干以减少变量。 |
| 夹爪 | [X1 提示](../integration/x1_pear/prompts/x1-system.md) 写 angle_rad，客户端实际传 position_native，记录开度约 99.99 和 98.41，单位为原生百分比。动作中 width 正开、负关、零保持。统一读数单位，核实开闭端点和电流，不能把开度百分比当厘米。[示例配置](../integration/x1_pear/config.example.json) 的夹爪和工作区尚为空，开启执行会被拒绝。 |
| 动作分布 | 现有桥接每臂平移上限 5 cm、单轴转角 0.2 rad，YAM 示例里从前向转到下向涉及约 1.57 rad。先离线统计越界建议与坐标含义，不能把本地拒绝统计成模型失败。 |
| 协议与视角 | [官方消息构造](https://github.com/mit-han-lab/pear/blob/a27625030169fc96ed2db57511c83bc5d30833b3/pear/deploy/station/agent_loop/messages.py) 与本地自定义 X1 prompt、文本历史、全零终止有差别。X1 版当前读取三张 JPEG 原图，未继承 RoboAPI 中心裁剪。对同一场景分别测原图和裁剪，任务、提示、模型和状态保持一致。 |

本次 15 项本地测试通过，另用昨天的三路 JPEG 验证了请求顺序和模拟 JSON 回包。尚无 PEAR 在 X1 上的实测成功率。建议按历史帧单步、实时只推理、单臂空载小范围验证、桌面抓放、双臂叠积木的顺序推进。后续现场试动单独确认，避免 RoboAPI 与 PEAR 同时控制 X1。
