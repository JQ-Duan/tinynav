# 可选底盘适配器

Pi Plus 直接使用导航后端发布的 `/cmd_vel`，无需启动本目录的可执行文件。其他平台按需运行独立的 `tinynav_platform` 进程。进程默认不连接设备、不发布运动命令。两个硬件驱动的编译开关默认关闭。

## 构建与测试

使用 ROS 2 Humble、C++17、OpenCV、Eigen、JsonCpp 和 SQLite。下列命令从仓库根目录单独构建，不依赖相机、TensorRT 或 GTSAM。

```bash
source /opt/ros/humble/setup.bash
cmake -S platforms -B build-platforms -DBUILD_TESTING=ON
cmake --build build-platforms -j1 --target tinynav_platform platform_test adapter_test
ctest --test-dir build-platforms -R platform --output-on-failure
build-platforms/tinynav_platform --help
```

主工程启用 VIO 时也可构建这些目标，可执行文件位于 `build/platforms/`。可选项可以一起使用。

| 编译选项 | 用途 |
| --- | --- |
| `-DTINYNAV_ENABLE_LEKIWI=ON` | Linux 原生串口驱动，测试通过独立伪终端模拟三台舵机 |
| `-DTINYNAV_ENABLE_UNITREE=ON` | 查找已安装的 [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) CMake 包 |
| `-DUNITREE_SDK2_ROOT=/path/to/unitree_sdk2` | 启用 Unitree 时可直接使用包含对应架构预编译库的 SDK 源码目录 |

`platforms` 测试覆盖轨迹坐标变换、轮速换算和限幅。`platform_ros` 使用本机独立 ROS 域，重映射速度话题，检查禁用状态、仿真输出、暂停与超时停止。它不连接串口、Unitree 网络或实机。

## 运行约定

- `--platform simulator` 从 `/planning/trajectory_path` 的前两个位姿计算速度。规划器每 10 个 100 ms 样本发布一个位姿，相邻位姿相隔 1 秒。只有导航正在执行、跟踪有效且没有暂停时才输出 `/cmd_vel`。手工目标预览不产生速度。使用此模式时，保持主程序速度发布关闭，并将仿真和实机分置在不同 ROS 域。
- `--platform lekiwi --serial-port DEVICE` 订阅 `/cmd_vel`，向 `/lekiwi_control/cmd_vel` 回报限幅后的速度。与原 Python 适配器相比，改用导航后端已经检查时间戳、跟踪和暂停状态的速度，避免把 1 秒的位姿间隔按 0.1 秒换算。串口为 1 Mbaud。仅使用已配置为速度模式的 STS3215 底盘轮，左、后、右舵机编号分别是 7、8、9。启动时先读型号、模式和扭矩状态，再验证轮速目标已清零。退出时请求停止并恢复原扭矩状态。不修改 EEPROM，不操作机械臂。参考 [LeRobot 0.3.3 轮速模型](https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/robots/lekiwi/lekiwi.py) 和[寄存器表](https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/motors/feetech/tables.py)。
- `--platform unitree --robot MODEL --network-interface DEVICE` 使用 Go2、Go2W、B2、B2W 的 SportClient 或 G1 的 LocoClient。模型名用小写。订阅 `/cmd_vel` 与 `/service/command` 的 `play stand`、`play sit` 指令。发布 `/robot_status` 和四足机型的 `/battery`。姿态状态反映最近一次成功的指令，初值为 sitting。G1 沿用[原工程锁定的 SDK2 Python 版本](https://github.com/junlinp/unitree_sdk2_python/blob/800103eab7e045336b1c40186cda5023dbd05821/unitree_sdk2py/g1/loco/g1_loco_client.py)中的 706 号转换，部署前需确认固件一致。
- `--robot` 决定限速，默认 `pi_plus`，应与主程序一致。启用运动必须显式传入 `--enable-motion`。硬件模式需要上游独立启用命令发布。硬件适配器接收 ROS 域中其他发布者的 `/cmd_vel`，部署时需隔离无关发布者。DDS 源时间戳缺失、超前超过 100 ms 或落后超过 400 ms 的命令均不执行。连续 400 ms 未收到速度时请求停止。进程崩溃、断电或物理链路故障时仍需要底盘自身的急停和超时保护。
