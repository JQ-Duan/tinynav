#pragma once
#include <opencv2/core.hpp>

namespace tinynav::maps {

// Per-frame occupancy evidence, stored as double [x, y, z].
cv::Mat raycast(const cv::Mat& depth_meters, const cv::Matx44d& T, const cv::Matx33d& K,
                cv::Vec3i shape, cv::Vec3d origin, int step, double resolution,
                bool filter_ground, std::size_t* observed = nullptr);

}  // namespace tinynav::maps
