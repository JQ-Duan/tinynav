# TinyNav 地图存储

每份地图使用一个目录。数值数据保存在 `map.sqlite3`，`pois.json`、图像、视频及时间戳索引等文件保留在原相对位置。C++ 通过 SQLite 读取数值数据，使用已有的 OpenCV 和前端特征类型，无需启动 Python。视频解码和界面上的 POI 编辑由上层负责。

## 独立构建与校验

在仓库根目录执行。需要 CMake 3.16、C++17、OpenCV 4 的 core 模块和 SQLite 3.24 或以上的开发包。Linux 下可单独构建存储模块，无需 ROS、GTSAM、TensorRT 或相机。

```bash
cmake -S maps -B build-maps -DCMAKE_BUILD_TYPE=Release
cmake --build build-maps --parallel 2
ctest --test-dir build-maps --output-on-failure
```

从整个项目构建时，可执行文件位于构建目录的 `maps/` 下。只读校验支持地图目录或数据库文件。

```bash
build-maps/tinynav_map_check "$MAP_DIR"
build-maps/tinynav_map_check --navigation "$MAP_DIR"
build-maps/map_keyframe_test "$MAP_DIR/map.sqlite3"
```

第一条执行 SQLite 结构检查，逐条检查类型、形状和字节数。第二条还会加载相机内参、双目基线、占据栅格、距离场及 VLAD 词典，检查关键帧时间戳集合并逐帧解码。第三条会将位姿、深度及特征重新编码并逐字节比较。以上检查不启动机器人，也不测量定位精度。

## 从 10 月 Python 工程迁移

仅用自己信任的旧地图。旧工程使用 pickle，导入器只放行所需的 NumPy 类型。转换需要 Python 3、NumPy 和支持原始数据库格式的 dbm 后端。停止原地图的写入后，在仓库根目录执行。将 `OLD_MAP` 设为原地图目录，`MAP_DIR` 设为尚不存在的新目录。

```bash
python3 -B tools/convert_legacy_map.py "$OLD_MAP" "$MAP_DIR"
build-maps/tinynav_map_check --navigation "$MAP_DIR"
```

转换工具只读打开原文件，在目标目录旁的临时目录写入。检查完成后再重命名为正式目录。它不覆盖已有目录，不修改当前地图链接，不重编码视频。缺失的可选标定保留为缺失状态。可用以下命令复测转换和 C++ 接口。

```bash
cmake -S maps -B build-maps -DTINYNAV_TEST_LEGACY_IMPORT=ON
cmake --build build-maps --parallel 2
ctest --test-dir build-maps --output-on-failure
```

## 读写接口

基础库为 `tinynav_maps`。需要关键帧编解码和导航地图加载时链接 `tinynav_keyframes`。每个线程使用自己的连接。默认只读，`OpenMode::Create` 只能新建，`OpenMode::Update` 只能打开已有的兼容数据库。每次 `write` 是一个事务，默认拒绝重复字段，显式指定 `WriteMode::Upsert` 可只更新提交的字段。

```cpp
#include "maps/navigation_map.hpp"

using namespace tinynav::maps;

void store_frame(MapStore& writer, const Keyframe& keyframe, const Array& vlad) {
    auto fields = encode_keyframe(keyframe);
    fields.emplace("vlad_descriptor", vlad);
    writer.write(Scope::Frame, keyframe.features.timestamp_ns, fields);
}

void read_first(const std::filesystem::path& directory) {
    MapStore db(directory / "map.sqlite3");
    auto map = load_navigation_map(db);
    const auto stamp = map.stamps.front();
    auto vlad = read_vlad(db, map, stamp);
    auto frame = read_keyframe(db, map, stamp, 1);
    auto embedding = db.get(Scope::Frame, stamp, "embedding");
}
```

`read_keyframe` 的最后一个参数是本次运行分配的帧编号。持久索引使用原始纳秒时间戳，传递时始终保持 `int64_t`。可用 `stamps(Scope::Odom)` 遍历连续里程计，用 `read(Scope::Odom, stamp)` 读取该时刻的位姿和速度。地图加载只常驻标定、栅格、词典和有序时间戳，按需获取指定帧的深度、局部特征或 VLAD 描述子。

## 数据格式 v1

[建表脚本](schema.sql) 同时用于 C++ 新建地图与 Python 离线迁移。`application_id=0x544e4156`，`user_version=1`。主键是 `(scope, stamp_ns, name)`，各时间轴相互独立。

| scope | stamp_ns | 字段 |
| --- | --- | --- |
| `map` | 固定为 0 | `intrinsics`、`baseline`、`occupancy_grid`、`occupancy_meta`、`sdf_map`、`vlad_centres`、可选标定和坐标变换 |
| `frame` | 关键帧时间戳 | `pose`、`depth`、`features.kpts`、`features.mask`、`features.descps`、可选 `features.scores`、`vlad_descriptor`、`embedding`、`patch_tokens`、`semantic_embedding` |
| `odom` | 连续里程计时间戳 | `pose`、有记录时的 `velocity` |

每行以 `dtype` 标记元素类型，`shape` 使用逗号分隔的维度，标量的形状为空字符串。BLOB 保存小端、C 顺序的连续字节。零长度数组与标量分开表示。单通道 OpenCV 矩阵使用 `Array::from_mat` 和 `to_mat`，非连续视图会按有效元素复制。标量和一维数组转换后分别为 1×1 和 N×1，布尔掩码映射为 CV_8U。需要保留原始维度、布尔标记或 OpenCV 无对应类型的 64 位整数时，直接保留 `Array`。

位姿为 4×4 双精度相机到地图变换。深度为米制单精度图像。栅格顺序为 x、y、z，`occupancy_meta` 依次保存三个原点坐标和分辨率。保留特征的全部槽位及有效掩码，防止跨帧匹配索引发生偏移。
