/*
本文件用于定义某个时刻。设备的位姿，速度以及IMU偏置信息。
用于vio窗口优化与imu连续预测等模块共同使用
*/
#pragma once

#include <opencv2/core.hpp>

#include <cstdint>

namespace tinynav {

struct ImuBias {
    cv::Vec3d accelerometer_mps2{};
    cv::Vec3d gyroscope_radps{};
};

// Local world frame has gravity along -Z. Pose maps IMU coordinates to world;
// velocity is expressed in world, biases in the incoming IMU measurement axes.
struct NavState {
    std::uint64_t frame_id{};
    std::int64_t timestamp_ns{};
    cv::Matx44d T_world_imu{cv::Matx44d::eye()};
    cv::Vec3d velocity_world_mps{};
    ImuBias bias;
};

}  // namespace tinynav
