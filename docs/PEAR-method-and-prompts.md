# PEAR 的方法、system prompt 与 GPT-6 Astra 替代方案

核对日期：2026-12-10。PEAR 源码固定到 `dfcd661046bc4407b98760c41b2fc4356484fbed`。实际操作从[接入交接文档](../integration/x1_pear/README.md)开始。

## 1. 先区分项目、模型和控制器

PEAR 的全名是 **Post-training Engine for Agentic Robotics**：它包含训练基础设施、机器人交互协议、模型部署与真机运行代码。作者用这套系统训练出的发布模型是 Qwen3.8-27B-PEAR。平常说“跑 PEAR”，可能只是运行这个模型及其观察—动作循环，并不意味着重新训练。[论文](https://arxiv.org/html/2611.18562v1)、[代码](https://github.com/mit-han-lab/pear)

我们接入 X1 时，各层职责是：

```text
任务 + 三路 RGB + 实测末端状态 + 之前动作结果
                    ↓
        PEAR 模型 或 GPT-6 Astra
                    ↓
   每只手的 XYZ/RPY 增量 + 夹爪开/闭/保持
                    ↓
 X1 适配器：单位、坐标、边界、请求和结果关联
                    ↓
 KSystem：已有 IK + 运动规划 + 躯干协调 + 电机控制
                    ↓
             停稳后采集下一轮
```

模型决定下一步目标，KSystem 决定如何实现。按你的要求保留 KSystem IK 和规划，不接入 cuRobo，也不调用 YAM 的驱动或 IK。

## 2. system prompt 实际写了什么

已将原文件保存在本项目，可以直接阅读：

- [原版通用 system prompt](../integration/x1_pear/prompts/pear-upstream-system.md)
- [原版 YAM 双臂环境说明](../integration/x1_pear/prompts/pear-upstream-yam.md)
- [本项目实际使用的 X1 system prompt](../integration/x1_pear/prompts/x1-system.md)

原版不是一段“请完成抓取”的自然语言提示，而是明确规定每轮交互协议。通用模板的含义如下：

| 部分 | 告诉模型什么 |
|---|---|
| OBSERVATION | 每轮给真实状态和相机图像；机器人由命名部件和命名量组成 |
| ACTION | 输出各量相对于当前值的变化；位置单位厘米，角度单位弧度，0 不变 |
| EXECUTION | 机器人到达目标并停稳，或被阻止而停下后，再获得下一轮观察 |
| RESPONSE FORMAT | 末尾只能有一个包含动作的 fenced JSON 块，后面不再追加文字 |
| environment / TASK | 插入特定机器人的坐标、相机、姿态说明和本次任务 |

例如，`left_arm.z=2` 是“基于当前实测值升高 2 cm”，不是“移动到 z=2 cm”。六个末端量都要写，另一只手及两个夹爪也要给出动作；不能只输出一句“拿起杯子”。[上游模板](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/pear/deploy/station/agent_loop/system_prompt.md)

YAM 的附加提示词还描述了双臂基座中点坐标系、初始夹爪朝向、头/腕相机视角和结束时回到初始附近的约定。这些是 **YAM 的事实**，不能照抄给 X1。[YAM 环境提示词](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/pear/deploy/station/control/robots/yam/prompts/bimanual_pose.md)

X1 版改为 KSystem `base_link` 和实测 `ee_xquat_in_base`，明确 XYZW 四元数换算、左右臂编号、手摄来源、夹爪端点语义、未标定的 TCP、允许躯干辅助和单步范围。夹爪状态目前只有角度，没有虚构厘米开口量。它要求结构化动作，不要求展示模型私有推理。

注意：上游部署的夹爪 `width` 实际按符号开/闭，不按数值精确移动几厘米；RPY 增量按 Euler 分量相加，也不是随意左乘一个增量四元数。这些差别已在适配器中显式处理。[上游动作规划](https://github.com/mit-han-lab/pear/blob/dfcd661046bc4407b98760c41b2fc4356484fbed/pear/deploy/station/control/robots/yam/motion/planning.py)

## 3. Method：模型为什么会操作机器人

推理时，每轮将图像、状态、任务与历史交给模型，生成一个末端目标，执行结束后重新观察。模型负责从图像理解物体和判断动作效果；基础协议不要求外接深度、分割、抓取技能库。[项目方法介绍](https://mit-han-lab.github.io/pear-blog/)

训练时，作者从 Qwen3.8-27B 出发，只在仿真里做机器人任务 RL，不使用示范或 SFT。整段任务成功奖励为 1，失败为 0；同任务、同初始状态的一组轨迹采用 GRPO 的组内标准化优势：

\[
A_i=\frac{R_i-\operatorname{mean}(R)}{\operatorname{std}(R)+\epsilon}.
\]

轨迹内生成的 token 共用该优势。更新采用无 PPO clipping 的 REINFORCE 形式，并用 score centering 处理异步采样策略滞后；全成功或全失败组被替换。训练课程先用 LIBERO 的 Goal/Spatial/Object，再加入 Long，最后转到 RoboDojo 的两个双臂任务。[论文 §3](https://arxiv.org/html/2611.18562v1#S3)

因此，模型能力来自训练后权重，prompt 负责说明操作接口和当前机器人。把原 prompt 复制给未训练的普通模型，不等于获得 PEAR 权重中的机器人能力；换用更强的通用模型则是另一种策略来源。

## 4. 没有部署 PEAR，能否直接换 GPT-6 Astra

**可以替代模型层，无须先买 GPU 或下载 PEAR 权重。** 官方 API 的实际模型 ID 为 `gpt-6-astra`，支持图像输入和 Responses，支持 low/medium/high/xhigh/max 推理强度。我们提供了 `--provider openai` 入口。[官方模型文档](https://developers.openai.com/api/docs/models/gpt-6-astra)

“替代”意味着它接收同样的观察并输出同样的动作，再由同一个 X1 适配器交给 KSystem。不是让云端模型直接连机器人，也不是让 Astra 替代 KSystem IK。模型服务无需持有机器人 Token。

作者已经用 GPT-6 Astra 做过同协议比较：LIBERO 上 medium 为 49.3%，max 为 80.6%，PEAR xhigh 为 74.4%。这表明 Astra 是有实验依据的候选，但这些是 LIBERO 仿真结果，不能推导出当前 X1 抓取成功率，也不能把不同 effort 当成同等延迟或成本。[项目 Figure 2](https://mit-han-lab.github.io/pear-blog/)

| 选择 | 需要什么 | 实际差别 |
|---|---|---|
| GPT-6 Astra API | API key、模型权限、网络与按量费用 | 省去模型部署；现场图像发往配置的 API；延迟取决于网络与推理 |
| 本地/自有服务器 PEAR | 对应 GPU、权重、vLLM 环境 | 自己管理模型服务、显存和版本；可以保留图像在自己的网络 |
| 当前聊天中的 Astra | 人工交互、工具访问 | 可协助观察调试；不会自动变成外部 Python 程序可用的 API 会话 |

当前可以先完成采集和离线预览。真实自动任务还缺 API 或 PEAR 服务、工作区域测量、夹爪参数与运动联调；代码准备不代表这些已经验证。初次可以用一轮“全零动作”检查图像输入、返回格式和账户权限，再做现场限定范围的小步运动测试。

## 5. 本版与原论文的区别

本版保留 RGB + 实测状态 → 末端动作 → 控制器执行的结构；改用 X1 提示词、KSystem 全身 IK/规划、单步和工作区限制。当前采集是约 11 秒的快照桥接，历史保留状态/动作/结果文本，没有完整历史图像。遇到控制失败先终止，不自动重试；全零动作停止循环，不自动宣称任务成功。这些工程选择意味着不能直接引用论文成功率作为本项目效果。

需要严格复现实验时，再补全上游上下文、采样参数、任务终止评估及统一对照设置。当前优先目标是可检查的真机接入，而不是声称已经复现论文。
