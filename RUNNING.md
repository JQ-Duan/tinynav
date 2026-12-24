# TinyNav C++ 运行指南

本工程按十月 ZED Mini 版迁移机器人运行链路和 Web 后端。Dart 界面沿用原来的静态构建。Python 仅用于部分测试、可信旧地图转换、离线分词与轨迹对照。运行时无需启动原版 Python 节点。

## 本机快速检查

在 tinynav_cpp 仓库根目录执行。启动脚本会加载本机 ROS 2 Humble、项目内的 GTSAM，以及同级 tinynav-main 的模型和网页目录。也可以直接调用 build-runtime/tinynav，先加载 ROS 和 GTSAM 的动态库路径。

```bash
bash tools/tinynav.sh --help
bag=../tinynav-main/tinynav_db/rosbags/bag_2026_10_04_03_16_07
bash tools/tinynav.sh replay --orb --bag "$bag"
```

在有本地验收数据的工作区，可以直接使用配套 CPU 地图。

```bash
bash tools/tinynav.sh replay --orb --bag "$bag" --map build-runtime/validation/maps/orb_demo
```

回放只读取指定传感器数据。它跳过包内的底盘指令、旧位姿和任务消息。加 `--csv 新文件路径` 可保存相机位姿，包含纳秒时间戳、视觉有效位、关键帧标志和世界系下 3×4 变换矩阵。视觉状态不足，或指定地图后没有一次有效定位，进程返回 2。

## 编译与测试

需要 C++17、CMake 3.21 以上版本、ROS 2 Humble 及 rosbag2 SQLite 插件、OpenCV 4、SQLite3、Eigen3、Boost.System 和 JsonCpp。完整运行预设需 GTSAM 4.2 及 gtsam_unstable。测试使用系统 Python 3、NumPy、ROS 消息包和 rclpy。测试会在环回地址开临时端口，ROS 测试使用独立域。

本机的 GTSAM 位于 `build-deps/gtsam-4.2`。若其他机器还没有这套依赖，可用已有的 GTSAM 4.2 源码目录配置安装。下列 GTSAM_SRC 指向源码根目录。

```bash
cmake -S "$GTSAM_SRC" -B build-deps/gtsam-build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/build-deps/gtsam-4.2" \
  -DGTSAM_BUILD_UNSTABLE=ON -DGTSAM_USE_SYSTEM_EIGEN=ON \
  -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
  -DGTSAM_BUILD_PYTHON=OFF -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
  -DGTSAM_WITH_TBB=OFF -DGTSAM_BUILD_TIMING_ALWAYS=OFF
cmake --build build-deps/gtsam-build --parallel 2 --target install
```

编译完整运行版并包含可选的旧图转换测试。

```bash
source /opt/ros/humble/setup.bash
cmake --preset runtime -DTINYNAV_TEST_LEGACY_IMPORT=ON
cmake --build --preset runtime
ctest --preset runtime
```

直接运行普通 CMake 配置时，`TINYNAV_ENABLE_VIO` 默认为 OFF，主入口仅做传感器接收。完整运行版使用上面的 runtime 预设。若只需操作 SQLite 地图，可参考 [独立构建说明](maps/README.md)。

## 选择图像算法

| 配置 | 视觉与地图描述子 | 使用条件 |
| --- | --- | --- |
| `--orb` | ORB 特征、Hamming 匹配、灰度图像块 VLAD | CPU 回放、建图、开发联调。只加载配套 CPU 地图 |
| `--model-dir DIR` | SuperPoint、LightGlue、DINOv2，按需使用 SigLIP | 启用 TensorRT，提供与设备匹配的引擎。旧版 DINOv2 地图走此路径 |
| `--depth zed` | 已对齐左目的米制深度 | 默认设置。32FC1 的单位为米。16UC1 需要指定 `--integer-depth-scale` |
| `--depth retinify` | TensorRT 双目视差转深度 | 双目输入，允许录包没有深度话题 |

在安装 ZED SDK 5、CUDA 和 TensorRT 的目标机执行。仅用外部 ROS 相机时可在配置阶段关闭 `TINYNAV_ENABLE_ZED`。

```bash
source /opt/ros/humble/setup.bash
cmake --preset jetson
cmake --build --preset jetson
export TINYNAV_BUILD_DIR="$PWD/build-jetson"
```

模型文件使用主机架构后缀。Jetson 对应 `superpoint_fp16_dynamic_aarch64.plan`、`lightglue_trt85_safe_fp16_aarch64.plan` 或 `lightglue_fp16_aarch64.plan`、`dinov2_base_224x224_fp16_aarch64.plan`。按功能增加 `retinify_0_1_5_dynamic_aarch64.plan` 与 `siglip_vit_b_16_webli_image_fp16_aarch64.plan`。模型、SDK、录包、网页构建产物与本地地图均由部署环境提供。引擎缺失或不兼容会报告错误，CPU 模式需要显式选择。

## 建图与载图

```bash
db=./tinynav_db_cpp
map="$db/maps/test_$(date +%Y%m%d_%H%M%S)"
bash tools/tinynav.sh map --orb --bag "$bag" --output "$map"
build-runtime/maps/tinynav_map_check --navigation "$map"
bash tools/tinynav.sh replay --orb --bag "$bag" --map "$map"
```

新目录必须尚未存在。构建完成后一次性发布目录，包含 `map.sqlite3`、`images/`、`pois.json`、二维预览、COLMAP 稀疏模型、PLY 和 NeRF 变换。有同戳彩色帧时额外生成 `rgb/`。彩色帧或标定不完整时，导出统一使用左目图像和标定。新图初始兴趣点是原点 home。建图、载图和定位共用同一套相机配置与特征模式。

[旧图转换](maps/README.md) 只在离线处理可信 Python 数据时用到 shelve 和 pickle。旧图中的数值、描述子和地图标定可无损迁移，转换不会将已有的神经网络描述子变成 ORB。详见 [地图算法](mapping/README.md) 和 [语义检索](semantics/README.md)。

## 实时处理和 Web

```bash
bash tools/tinynav.sh serve --orb --legacy-axes \
  --db build-runtime/validation --site ../tinynav-main/app/frontend/build/web
```

打开 [本机页面](http://127.0.0.1:8000)，设备地址填 `127.0.0.1`。原 Dart 客户端固定访问 8000 端口。服务默认绑定本机环回地址，没有内置账户认证。上述示例允许查看验收地图及接收实时 ROS 输入，运动保持禁用。自动选图可加 `--map DIR`。只启动实时定位和导航时使用 `live` 子命令。

- 相机可以使用现有 ROS 驱动，或独立运行 [ZED 桥接](zed/README.md) 的 `--sensor-only --publish-color` 模式。运行 C++ VIO 时，保持单一里程计发布源。
- 默认传感器前缀为 `/camera/camera/`，需要 `infra1/image_rect_raw`、`infra2/image_rect_raw`、两路 `camera_info`、`imu`，使用相机深度时还需 `depth/image_rect_raw`。图像按相同时间戳同步。双目的 P 矩阵应给出正基线。实时原始图像和 IMU 默认为可靠 QoS，可用 ROS 参数 `image_reliable` 和 `imu_reliable` 调整。
- `--extrinsic FILE` 从纯文本读取按行排列的 16 个值，表示相机到 IMU 的刚体变换，平移以米为单位。`--legacy-axes` 采用原版相机与 IMU 共轴约定和静止启动估计。离线未传外参时也采用该约定。保持设备静止完成初始化。
- 默认视觉处理上限 4 Hz，可用 `--hz` 调整。连续预测按 IMU 的时间戳推进。过大的盲推步进会从发布结果中排除。导航检查地图标识、跟踪状态和定位时效。
- 默认机型为 `pi_plus`。运动需显式开启 `--enable-motion`，并限定在提供外参的在线 TensorRT 模式。CPU 和回放均禁用运动。外部底盘适配器另行启动，见 [底盘说明](platforms/README.md)。本次未进行实机运动验收。
- 支持 `TINYNAV_DB_PATH`、`TINYNAV_SITE`、`TINYNAV_MODEL_DIR`、`TINYNAV_DEPTH_SOURCE`、`TINYNAV_MAX_PERCEPTION_HZ`、`ROBOT_TYPE` 及两种 IMU 噪声密度环境变量。命令行选项优先。
- Web 管理录包、建图、选图、兴趣点、任务和状态。相机及平台进程独立管理。录制 SVO2 使用 ZED 节点服务。见 [HTTP、WebSocket 与 ROS 服务说明](web/README.md)。

## 验证范围

本机 27 项完整测试及关闭 VIO 的 11 项测试通过。验证还使用了真实录包、静态 Dart 文件和项目编译产物。数据与限制见 [迁移验收记录](VALIDATION.md)。
