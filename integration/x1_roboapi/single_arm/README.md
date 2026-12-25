# X1 右臂单臂标定（RoboAPI 0.5.0）

2026-12-11：用户决定暂不处理左 J6，改用右臂单臂模式。官方单臂控制台为 http://127.0.0.1:8082/#settings/devices 。旧双臂页面仍在 8080，适配器因左臂异常关闭而显示离线，不代表机器人网络断线。旧右臂六项方向记录保留，不能作为单臂平面标定文件。

## 当前状态

- 已安装本目录的 `roboapi-x1-right` 插件，通过官方 arm/gripper/camera entry points 注册，不修改 RoboAPI 安装包。
- 右臂真实关节及法兰姿态、右腕相机已在官方单臂页面连接。法兰使用 `r_link7`，SDK 四元数为 WXYZ，KSystem 为 XYZW；转换由测试覆盖。
- 右腕相机使用 handcam pair 0 的 left eye / camera_id 1。传输 1280×720、上限 10 fps，用于本次预览；尚未验证策略所需的 30 Hz 全链路。图像不裁剪、不翻转，保留真实采样时效。
- 页面停在“调整初始位置”步骤，没有记录 Home，没有移动任何关节，没有使能示教，没有初始化夹爪，没有运行模型。
- 官方要求夹爪竖直朝下、距台面 30–50 cm。必须先确认参考桌面、空闲接触区域和台面高度，再用 KSystem 准备右臂姿态；保持左臂和躯干。当前水平朝前姿态不能直接当成此流程的正确 Home。

## 官方流程

1. 使用 KSystem 本体界面或已核对的原生 IK 动作准备右臂 Home；本插件采用 pendant 流程，没有自动开启拖动示教。
2. 停稳后从官方界面记录 Home。
3. 保持工具朝向和同一固定接触点，在真实水平参考面上记录 A、B、C。A→B 定义 task +X；C 不在 AB 线上。不能用虚构点或未经接触核验的命令目标冒充实测标定。
4. 记录 C 会自动请求回到 Home；必须在此前准备该次回程。只记录已评估的目标和实际参考区域。
5. 原生回程完成、官方独立读取确认后，在界面保存。文件在 `../runtime/single-right/calibration.json`。

## 回程接入与限制

`returns.py` 仅用于官方标定回程：暂存官方产生的路径，在派发结束、读取末端反馈时分为约 2 cm 的有限轨迹，交给 KSystem `FollowXquatTrajectoryReq`。因此它不是实时 30 Hz Servo/策略执行器，实际动作会晚于官方路径派发开始。

回程需要 `../runtime/single-right/return-permit.json`：arm_id 必须为 1，purpose 必须为 `single-right-calibration-return`，必须给出当前 server_boot_id、有效期、已记录的 destination_flange_wxyz 和现场核对的 ee_box_base_m。程序不会自动创建此文件。一次消费后不重放；失败记录锁存，必须检查解决后才能新建回程。当前没有回程许可，自动回程未在真机验证。

每段保持原生 arm_only IK、碰撞检查、20 N 外力限制及已有状态/左臂/躯干监测；不发送左臂、躯干或底盘目标。Stop 中止受本插件管理的回程并保持姿态，不收臂、不失能。没有改变生产双臂配置中的 verified 标记。

普通控制 connect、策略 Servo、夹爪初始化及恢复均未开放；完成平面标定不等于具备任务执行条件。之后还需单独验证右夹爪端点、工作区、真实执行器和摄像头链路。

## 启动

项目虚拟环境中已安装插件。启动只读预览：

```sh
integration/x1_roboapi/.venv/bin/roboapi http --config integration/x1_roboapi/runtime/single-right/config.yaml
```

配置选择 `poke-aurora-mono`，API 密钥只引用既有临时私密文件，不写入插件或本文档。打开页面不启动推理或机器人运动。
