# Policy Lab · X1 真机评测

[GitHub Pages 公开站](https://zyh-lightyear.github.io/x1-policy-lab/) · [发布仓库](https://github.com/ZYH-Lightyear/x1-policy-lab)

### 更新公开站

在本地确认目录中每一条录像、标签和备注均可以公开，然后在本目录运行以下命令。

```bash
bash deploy/pages.sh
```

脚本会导出每次实验的第一条视频源，压缩封面和录像，将只读网页提交到独立的 `pages/` Git 仓库并推送至 main。Pages 从 main 根目录自动发布，访问者无需连接 H20。需要 Node.js、FFmpeg、Git，以及安装 Pillow 的 Python 环境（可以指定 `POLICY_PYTHON`）。网站只展示目录里的录像。Git 会保留此前提交的历史，即使从目录里移除条目，已公开的原链接也可能继续有效。

### 本地管理

浏览器打开 [策略总览](http://127.0.0.1:18797/)。如果本机服务未运行，在本目录执行 `node server.mjs`。只需 Node.js，无需启动机器人、推理服务或安装依赖。

- 首页每个策略和任务组合显示最近一段。进入策略或「实验录像」查看全部记录。按 / 搜索任务、原始指令、策略、模型或备注。
- 点录像打开原片。多视角素材可以在同一播放进度切换。录制时间轴未做硬件同步。
- 点击「编辑结果与链接」填写评测结果、备注或 OneDrive 等网盘分享链接。保存后写入本机 `catalog.json`。网盘链接以新标签打开，访问权限由网盘管理。没有上传动作。

## Astra 任务回放

[公开页](https://zyh-lightyear.github.io/x1-policy-lab/#policy/astra) 收录 2026 年 12 月 22 日 X1 手板 3 的三段成功操作。时间取原始录屏开始时间，章节时间相对发布片段。Astra 按操作会话归类，X1 Control 左上角的名称只用于显示。三段均以原速保存，播放器可选 2× 和 5×。同一次运行的加速副本不单独计数。

| 录屏开始 | 任务 | 时长 | 本地文件 |
|---|---|---|---|
| 14:34 | 扶正水瓶 | 03:28 | [重新摆放后的成功片段](media/astra/20261222-143440.mp4) |
| 15:10 | 美工刀入杯 | 05:05 | [抓取到放入蓝杯](media/astra/20261222-151052.mp4) |
| 18:02 | 扶正水瓶 | 05:39 | [去除开头 8 秒界面调整及上下黑边](media/astra/20261222-180253.mp4) |

## 首批记录

2026 年 12 月 11 日至 17 日，共 32 段，约 96 分 28 秒。按一次运行归档。相同指令不同次尝试保留。同一运行的独立视角只算一次。没有动作的空片、演示素材和未录制的试验不参与录像统计。

| 任务 | RoboAPI | Ora |
|---|---:|---:|
| 积木入容器 | 4 | 1 |
| 扶正水杯 | 7 | 0 |
| 叠积木 | 6 | 0 |
| 美工刀入盒 | 11 | 0 |
| 扶正水瓶 | 3 | 0 |

RoboAPI 的 17 段单视角来自 `integration/x1_roboapi/runtime/console/tasks`，另有 14 段来自同一运行的 `integration/x1_roboapi/runtime/recordings`，包含合成画面、头摄、左腕和右腕。优先使用 run.json 的开始时间，缺失时按视频修改时间减片长估算。Ora 来自 `work/ora-recordings/20261217-144629-387834/review.mp4`，保留三路画面、模型输出及 TCP 反馈。

结果按片段末尾可见状态和已有实验记录初标。未完成只表示该录像结束时未达到目标。遮挡、夹持状态不明或可能有人工协助的片段留待复核。没有根据控制器返回值自动打分。参考资料包括 `work/stack-*/README.md`、`RoboAPI_蓝杯扶正_2026-12-14/README.md` 和 `work/roboapi-task-execution-20261211/execution.jsonl`。部分运行接续上一次动作，不宜直接用于计算独立试验成功率。

另有 12 月 16 日 Ora「把红色积木拿起来」单动作块测试，见 [回执](../work/ora-runs/20261216-193552-851ce28a73/receipt.json)。只记录执行 5 步，没有录像，没有计作一次成功抓取。

## 分享

- `node export.mjs --portable` 生成 `portable/`，包含每次实验的第一条视频源。多视角运行默认取合成画面。把整个文件夹拷走或压缩放到网盘，下载解压后双击 index.html 即可播放。
- `node export.mjs` 生成 `dist/`，只有页面、封面、评测数据和已填写的链接。适合静态托管，不含视频。没有填链接的记录会显示「尚未添加网盘链接」。在本地页面保存修改后，重新运行相应导出命令以刷新快照。
- 两种导出均只读。分享前确认封面、画面里的人员、备注和链接的访问范围。只共享目标目录即可。

## 添加记录

编辑 `catalog.json`，按现有格式向 policies 添加策略，向 runs 添加实验。策略 id 与实验 policy 对应。使用唯一的英文或数字 id，可以带短横线。任务分组来自 task，原始指令来自 prompt。time 使用带时区的 ISO 时间，duration 以秒为单位。poster 和 art 相对于 site 目录，views 用视角名对应项目根目录下的相对路径，第一项是主录像。只有网盘链接时 views 填空对象，link 填分享地址。刷新浏览器后自动显示新策略、任务和统计。

## H20 原片归档

站点保存在 H20 的 `/Knowin/agent_team/mnt/data/zyh/policy-eval`。服务只监听远端 `127.0.0.1:18797`，静态资源和主录像都在 H20。GitHub Pages 的播放与 H20 开关机无关。这里保留原片和 SSH 直连回放。

需要同步新原片到 H20 时，在本目录运行下面的命令。已传的录像会跳过，这条命令不会更新 GitHub Pages。

```bash
bash deploy/publish.sh
```

如果开发机重启，下面的命令会重新启动 H20 的本地只读站。

```bash
ssh huoshanyun_h20 'cd /Knowin/agent_team/mnt/data/zyh/policy-eval && bash launch.sh'
```

仅有 H20 SSH 权限的成员也可以在各自电脑使用下面的直连方式。保持终端打开，访问 [本机转发地址](http://127.0.0.1:28797/) 查看 H20 上的录像。这条线路不经过免费的公网转发服务。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:28797:127.0.0.1:18797 huoshanyun_h20
```

