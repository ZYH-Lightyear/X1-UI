# X1 右臂单臂标定插件（`methods.roboapi.single_arm`）

`methods.roboapi.single_arm` 为 RoboAPI 0.5.0 提供右臂单臂只读预览与受控平面标定回程插件：

- **动态设备标识**：`RightArmConfig`、`RightGripperConfig` 与 `RightCameraConfig` 从 `x1_core.profile.load_profile()` 动态派生 `connection_id`（`<machine_id>/right/<flange_frame>`、`<machine_id>/right/gripper`、`<machine_id>/handcam/pair<id>/left-eye-camera1`），零硬编码机器编号。
- **默认安全只读**：`live = False`；普通策略连接、Servo 与夹爪运动均默认锁定，仅在显式 `calibration=True` 且持有有效单次 `return-permit.json` 时开放 `<= 2 cm` 分段受控回程。
- **运行时目录**：默认位于 `<repo>/data/roboapi/runtime/single-right`（可通过 `X1_SINGLE_ARM_RUNTIME_DIR` 覆盖）。
