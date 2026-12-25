# X1 RoboAPI 方法包（`methods.roboapi`）

`methods.roboapi` 基于统一基础层 `x1_core`（`profile`、`protocol`、`remote.ssh`、`kinematics`、`trajectory`）提供精简的 RoboAPI 0.5.0 双臂 Robot Client、正式任务执行服务、三视角独立录制器及右臂单臂插件。

## 模块结构

| 模块 | 职责 |
|---|---|
| `server.py` | 本机回环 HTTP 服务（默认 `127.0.0.1:18766`），包含 Host/Origin 校验、默认 `423 Locked` 运动锁、`0.5s` 空白流式心跳与 `2.5s` Stop 确认 |
| `backend.py` | 状态/相机实时缓存、身份与 `CLOCK_MONOTONIC_RAW` 新鲜度检查、双臂轨迹转换与执行 |
| `task_execution.py` | 正式双臂任务执行入口：独立 `stop`/`action` 持久通道、无阻塞 `cancel` 与 KSystem 回执分类 |
| `task_recording.py` | 独立 10 Hz 三视角与合成 `1920x720` H.264 录像及逐帧 CSV/JSONL 归档 |
| `x1_console.py` / `console.sh` | 扩展 RoboAPI 0.5.0 双臂评测循环（`force_stop_settled` 重取图与 `target_unreachable`/`stability_violation` 0 步跳过） |
| `single_arm/` | 右臂单臂只读预览插件（从 `RobotProfile.machine_id` 动态派生 `connection_id`） |
