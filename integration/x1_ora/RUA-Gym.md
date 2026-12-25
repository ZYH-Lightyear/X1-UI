# RUA-Gym 独立评测用 Ora 9B 权重

在 H20 的 RUA-Gym 根目录可直接使用 `CKPT="$PWD/checkpoints/Ora-BF16"`。这个目录是 [Amazon-FAR/Ora-BF16](https://huggingface.co/Amazon-FAR/Ora-BF16/tree/88b958391af7f29bcbbd166727d104d45391b713) 的 BF16 主策略，包含模型、动作与文本分词器、相机处理和统计量。保留模型目录结构，单独复制 model.safetensors 会漏掉动作解码所需文件。DFlash2 是可选加速器，未下载。原始授权见官方模型卡。

```bash
# 从 rua_gym 根目录执行
export CKPT="$PWD/checkpoints/Ora-BF16"
(cd "$CKPT" && cat .download/verification.json && sha256sum -c .download/SHA256SUMS)
```

X1 使用 [Ora 源码](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da) 和[原生 SGLang 服务](https://github.com/amazon-far/Ora/blob/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da/serving/sglang/README.md)。H20 服务目录为 `/Knowin/agent_team/mnt/data/zyh/ora-x1`。可以复用已运行的端点。仅在服务和端口均空闲时于服务目录执行 `bash serve_sglang.sh 1 18372`。启动脚本依赖同目录的 env.sh 和已安装的官方环境。

模型端点为 `ws://127.0.0.1:18372/`，使用 MsgPack v6。动作空间见 `norm_stats.json` 的顶层键。实机预设按头、左腕、右腕读取 RGB 和 20 维实测状态。每臂为米制位置、旋转矩阵前两列、闭合量（0 开，1 关）。每组 5×20 动作以同一观测为基准，位置相加、姿态增量左乘、夹爪取绝对值。训练起始偏移 5 步，重规划步长 5 步，30 Hz。

RUA-Gym 独立测试时，需要把环境观测和动作空间与上述格式对齐。普通文本工具调用接口不能直接消费此动作块。此目录未修改 RUA-Gym 的训练脚本、模型注册或环境。尚未验证 RUA-Gym 环境闭环。
