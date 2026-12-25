# X1 Control · 手板 3

[打开网页](http://127.0.0.1:8787/) 。英文按钮适合 Skydive 直接看屏幕操作。页面只在本机监听。打开新页面不会使能、复位、夹持或移动机器人。

本地网页供人或能操作浏览器的模型使用。模型下拉框仅显示名称。浏览器向本机 Python 服务发送单步请求，服务直连 robot-311-hq 的 Manipulation，使用原生 IK 和轨迹规划。无需启动 8989 的 App、RoboAPI 服务或云端推理。共用仓库内的协议与相机代码。控制器凭据由 SSH 从 /fcali/manipulation/auth/token 读取，不写入网页或配置。头摄使用头板 pair 0，手板左腕 pair 1、右腕 pair 0，与本机型手板 runtime.toml 一致。

## 状态和操作

- **Monitor** 只读。当本机 X1 Control 已接通真机时，另一个标签页共享现有相机和关节数据。没有连接时显示 Preview。点击各画面右上角放大，按 Esc 恢复。
- **Preview** 使用 311 号手板 3 的静态样本。按钮只更新预览目标数字，图像和三维关节保持采样姿态，不代表 IK 结果。Reset preview 还原数字，刷新页面重新检测监看服务。
- **Connect X1** 使用现有 SSH 读取登录凭据，随后通过三条独立的 WebSocket 直连 X1 的 8990 端口，分别用于运动、取消和只读遥测。凭据只在进程内使用。关节状态由 KSystem 直接提供。视频通过本机 /cameras 接口异步读取。两个独立的 SSH 进程分别在 X1 头板和手部板（handcam）订阅 camera_gst，直接获取头摄与双腕 JPEG。无需运行 RoboAPI 服务。某块板的订阅进程退出后，只重连该板的相机，不重发动作。选择左臂或右臂。**Live** 下点击一次动作按钮发送一步，选择手臂、步长和坐标系不会发送动作。使用本页时请避免让 RoboAPI、Host 或其他客户端同时发运动命令。
- **World** 在 base_link 中平移，X 朝前、Y 朝左、Z 朝上。**Local** 使用所选夹爪当前 KSystem EE 坐标轴。旋转围绕当前末端点，World 左乘增量四元数、Local 右乘。目标由实测姿态换算到 arm_base_link，使用 KSystem 原生 arm_only IK，躯干固定。End effector 同时显示左右臂在 base_link 下的位置 X、Y、Z（毫米）、姿态 Roll、Pitch、Yaw（度）和夹爪开度（%）。
- 平移滑杆 1–100 mm，旋转 1° / 5° / 15°。夹爪 Open grip / Close grip 对应 100 / 0，开度条为原生百分比读数。三维图是现有 Host URDF 的简化显示，夹爪几何按开度估算，不用于控制。
- **Stop** 仅请求取消本页当前单臂步骤，不是物理急停。查看底部回执与实测反馈。**Disconnect** 关闭本页连接，不折叠、不释放电机。不要把关闭标签页当作停止命令。

## 连接与超时

- 真机页面通过 server.py 和 direct.py 发送动作。按键触发后读取 KSystem 状态和关节反馈，按真实位姿计算目标。发出前在本机检查取消标记，原来跨 SSH 等待 1 秒确认的步骤已退出网页控制路径。
- 连接时读取凭据最多等 15 秒，连接和控制都不等待相机，网页连接请求最多等 52 秒。直接查询状态的心跳等待上限为 5 秒。
- 关节数据超过 1 秒未更新时，网页显示 Delayed，收到新反馈后自动恢复。控制通道断开时才显示 Offline。单步执行回执最多等待 90 秒，网页等待 100 秒。夹爪指令和取消请求的原生超时是 3 秒，网页等待取消响应 8 秒。若指令已发出却没收到回执，先检查真机状态，不自动重发。
- 相机失联或延迟只会在对应画面上标记 Camera offline 或 Delayed，不影响控制和 Stop。请勿依赖过期画面判断现场位置。

## 启动

项目内置 Python 脚本、界面和 Three.js 静态包，无需 npm 或模型服务。使用本机 Python 3.9+。需要已有 KSystem Manipulation，相机服务可选。连接地址和相机通道由本目录 config.json 指定。连接不需要将密码或 Token 填到网页。

```bash
cd /Users/zyh/knowin/x1/integration/x1_skydive
python3 -B server.py --port 8787
```

如果默认 SSH master 已失效，可在启动服务前为本进程单独建立连接。已有可用密钥时可直接连接。

```bash
export X1_SSH_HOST=root@192.168.80.99
export X1_SSH_SOCKET=/private/tmp/x1-311.sock
ssh -MNf -o ControlMaster=yes -o ControlPersist=8h -S "$X1_SSH_SOCKET" "$X1_SSH_HOST"
python3 -B server.py
```

运行离线协议测试用 `../x1_roboapi/.venv/bin/python -B test_offline.py`。覆盖双臂、两套坐标系、正负方向、夹爪、模拟回执和取消。测试不访问真机。模型来自 work/official/ksystem-host 下的 HB200s_v3_26w42_3d。build_model.py 依赖 NumPy 和 fast-simplification，model-src.js 由 Three.js 0.180.0 和 esbuild 打包成 static/model.js。运行网页无需重新生成。

## UI 录像

点击 Record 开始，再点计时器结束，看到 Saved 后可关闭页面。录像保存在运行 WebUI 服务的电脑的 ~/Movies/X1 Control/，无需浏览器下载。录制期间请保持页面可见，后台标签页可能暂停刷新。
浏览器约每秒提交一段，服务写盘确认后才继续提交。异常退出时保留 .partial.webm，尚未提交的画面可能丢失。确认录制已结束后，可用下列命令为已保存部分重建索引，保留原文件。

    ffmpeg -i "文件名.partial.webm" -c copy "恢复.webm"

X1 Control 的头摄和双腕摄在源端缩放到宽 448 像素，每路最高 1.5 fps，网页每 600 ms 请求一次画面。仅影响本控制台，不修改 RoboAPI 的相机设置。
