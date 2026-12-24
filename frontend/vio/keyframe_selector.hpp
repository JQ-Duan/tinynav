#pragma once

#include "frontend/vio/vio_types.hpp"

namespace tinynav::frontend {

class KeyframeSelector {
public:
    explicit KeyframeSelector(KeyframeConfig config = {},
                              cv::Matx44d T_imu_camera = cv::Matx44d::eye());
    ~KeyframeSelector();

    // Compare CAMERA poses, including the camera/IMU lever arm. Thresholds are
    // strict (>); the rotation configuration is in degrees, not radians.
    bool should_select(const NavState& reference, const NavState& current) const;

private:
    const KeyframeConfig config_;
    const cv::Matx44d T_imu_camera_;
};

}  // namespace tinynav::frontend
