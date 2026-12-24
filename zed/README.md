# ZED Mini C++ 采集节点

`tinynav_zed` 直接调用 Stereolabs ZED SDK 5，独立于 TinyNav 的视觉前端。构建机器需要安装匹配的 ZED SDK、CUDA Toolkit、ROS 2、OpenCV 4、Eigen3 和 jsoncpp。从项目根目录运行以下命令。

```sh
cmake -S . -B build -DTINYNAV_ENABLE_ZED=ON
cmake --build build --target tinynav_zed
build/zed/tinynav_zed --sensor-only --publish-color
```

使用 TinyNav 的 C++ VIO 时请保留 `--sensor-only`，它关闭 SDK 位置跟踪和深度稳定，避免两个节点同时发布里程计。默认配置与十月 Python 版一致，省略这个开关会使用 SDK 跟踪。节点不会发送运动控制命令。

## 输入和参数

- 默认 VGA、30 FPS、PERFORMANCE 深度、0.2 到 20 米、GEN_1 跟踪。通过 `--resolution`、`--fps`、`--depth-mode`、`--min-depth`、`--max-depth`、`--tracking-mode` 调整。缩放输出时请同时设置 `--output-width` 和 `--output-height`。
- `--svo /absolute/file.svo2` 回放原始时间戳。回放保留待发布图像，实时采集仅保留一帧待发布图像以限制延迟。
- `--raw-evidence-dir /new/directory` 或环境变量 `TINYNAV_RAW_EVIDENCE_DIR` 启用原始 IMU、图像与深度统计、SDK 原始位姿等诊断记录。结束后检查 `complete.json` 的 `complete` 字段。
- 跟踪连续性参数包括 `--min-pose-confidence`、`--max-tracking-step`、`--max-tracking-speed`、`--max-tracking-angular-speed`、`--tracking-recovery-frames` 和 `--max-camera-tilt-deg`。连续稳定后仅修正偏航和平移，保留重力方向。关键帧由 `--keyframe-translation`、`--keyframe-rotation-deg` 和 3 秒间隔共同决定。
- 所有命令行参数都可改用 ROS 启动参数，例如 `--ros-args -p sensor_only:=true -p publish_color:=true`。相机配置在启动时读取。录制路径和空间预留可以在录制前在线设置。

## 消息和录制

`/camera/camera/` 下发布左右灰度图、相机参数、米制 32FC1 深度图、可选 BGR 彩图和 IMU。IMU 在独立线程采样，角速度和协方差转换为弧度制。订阅 `imu_raw` 时实时模式另发未校准样本。静态 TF 保留左右相机基线，SDK 跟踪通过 `world` 到 `camera` 的动态 TF 提供位姿，并发布 `/slam/odometry`、原始里程计、关键帧、深度和跟踪诊断。

`/zed/camera_metadata` 通过 transient local QoS 提供标定和配置。`/zed/capture_diagnostics` 每秒报告图像与 IMU 时钟偏差、IMU 频率、采集耗时、异常帧和队列丢帧。

```sh
ros2 param set /zed_bridge_node svo_output_path /absolute/new.svo2
ros2 param set /zed_bridge_node svo_min_free_gib 6.0
ros2 service call /zed/start_svo std_srvs/srv/Trigger '{}'
ros2 service call /zed/svo_status std_srvs/srv/Trigger '{}'
ros2 service call /zed/stop_svo std_srvs/srv/Trigger '{}'
```

录制要求全新的绝对路径，启动时检查预留空间和额外 1 GiB。节点写入同名 `.camera.json` 与 `.recording.json`。空间不足、SDK 停止、启动或编码连续 15 秒无进展会结束录制。检查 `stop_reason` 以确认原因。

## 无硬件验证

`BUILD_TESTING=ON` 时可以关闭 `TINYNAV_ENABLE_ZED` 编译模拟源测试。通过 `ctest --test-dir build -R '^zed_bridge$' --output-on-failure` 验证时间戳映射、重定位跳变、倾倒恢复、录制保护、ROS 话题、服务和异常退出。SDK 适配代码在 `sdk.cpp` 中单独编译。实机验收还需在目标 SDK 上检查相机打开、IMU 原生采样率、标定、SVO2 实际编码回放与运动轨迹。

接口参考见 [Camera](https://www.stereolabs.com/docs/api/classsl_1_1Camera.html)、[IMUData](https://www.stereolabs.com/docs/api/structsl_1_1SensorsData_1_1IMUData.html) 和 [PositionalTrackingParameters](https://www.stereolabs.com/docs/api/structsl_1_1PositionalTrackingParameters.html)。
