# C++ Web 服务

在 ROS 2 初始化之后创建 `tinynav::web::Server`。先销毁服务，再关闭 ROS。
默认地址是 `127.0.0.1:8000`。`Config.site` 指向 Dart 静态站点构建目录。
浏览器使用同一地址打开页面并访问接口。服务没有独立的用户认证，部署时应限制网络访问。

- `Config.root` 下的 `rosbags/` 保存 rosbag2 SQLite 录制包，`maps/` 保存新地图。建图函数通过 `Config.build` 注入，运行在独立线程。成功后原子切换 `map` 符号链接。已有的实体目录会保留。
- 文件管理中删除的目录移至 `trash/`，需要另行清理才能释放空间。地图使用 `map.sqlite3` 和 `pois.json`。关键点和投影图的坐标约定沿用原 Web 后端。
- `/nav/nodes/enable` 和 `/nav/nodes/disable` 通过 `/tinynav/map_path` 切换导航，空路径表示停止。单点任务等待该地图定位就绪，多点任务要求已有定位。取消任务发布空队列，并将 `/nav/active` 置为假。
- 默认禁用导航运动、遥控和坐下、站立动作。手动局部目标只供规划预览。允许遥控时，线速度各分量上限为 0.5 m/s，角速度上限为 1 rad/s。连接中断和超时 400 ms 都会触发零速度命令。
- `/ws/preview` 按需订阅图像话题。其他流包括 `status`、`pose`、`planning`、`map-update`、`nav-progress` 和 `teleop`。

需要 ROS 2 的 rosbag2_cpp 和 SQLite 存储插件、OpenCV、Boost.System、JsonCpp、SQLite3。
单独验证服务时在工程根目录运行以下命令。测试使用临时目录、本机回环和隔离 ROS 域 196，运动保持关闭。

```sh
source /opt/ros/humble/setup.bash
cmake -S web -B build/web -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build build/web --target tinynav_web_fixture
ctest --test-dir build/web -R '^web_api$' --output-on-failure
```

测试覆盖合成 ROS 话题、静态资源、HTTP、WebSocket、实际 rosbag2 录制、标记点编辑和模拟建图回调。真机与完整建图由集成环境验证。

## 录制与状态

录制中和无可读消息的目录不会出现在 `/files/bags`。存在消息但缺建图话题时，列表项给出 `ready=false` 和 `error`。停止录制后，缺少必要数据将返回 HTTP 422，保留已写出的文件以供排查。`/device/status` 和 `/bag/status` 的 `bagFileReady` 与 `bagError` 指示这些检查的结果。

检查内容包括 rosbag2 元数据、SQLite 数据文件、IMU、左右图像与相机内参各话题的消息类型和可读记录。使用相机深度时还检查深度图话题，Retinify 双目模式可省略该话题。IMU 连续性报告保存在 `imu_quality.json`。话题齐全仍需实际回放确认跟踪质量。

建图失败后 `rawState` 恢复 `idle`，`mapStatus` 和 `mapError` 保留失败状态及原因，页面可直接重试。失败时保留上次有效的地图链接。

`/service/state` 以 `std_msgs/String` 在状态变化及每秒更新。兼容 `/service/command` 的 `realsense_bag_record` 切换录制、`rosbag_build_map` 对当前录制包发起建图、`navigation` 切换地图定位。重复建图请求会被拒绝，运行中的任务继续执行。定位开关不会自动指定目标或激活运动。无效状态转换会在设备状态的 `serviceError` 字段给出原因。其他命令由各自的设备节点处理。

原版 Dart 页面固定连接输入地址的 8000 端口。使用 `--site` 指向已有的 `app/frontend/build/web`，在同一地址和 8000 端口打开页面，在设备设置中填写同一 IP。
