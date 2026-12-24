#include "frontend/vio/keyframe_selector.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tinynav::frontend {
namespace {

cv::Matx33d checked_rotation(const cv::Matx44d& pose) {
    for (double value : pose.val) {
        if (!std::isfinite(value)) throw std::invalid_argument("Keyframe pose contains a non-finite value");
    }
    for (int col = 0; col < 4; ++col) {
        if (std::abs(pose(3, col) - (col == 3 ? 1.0 : 0.0)) > 1e-8) {
            throw std::invalid_argument("Keyframe pose must be a homogeneous transform");
        }
    }
    const cv::Matx33d rotation(pose(0, 0), pose(0, 1), pose(0, 2),
                               pose(1, 0), pose(1, 1), pose(1, 2),
                               pose(2, 0), pose(2, 1), pose(2, 2));
    if (cv::norm(rotation.t() * rotation - cv::Matx33d::eye()) > 1e-6 ||
        std::abs(cv::determinant(rotation) - 1.0) > 1e-6) {
        throw std::invalid_argument("Keyframe pose rotation must be orthonormal with determinant one");
    }
    return rotation;
}

}  // namespace

KeyframeSelector::KeyframeSelector(KeyframeConfig config, cv::Matx44d T_imu_camera)
    : config_(config), T_imu_camera_(T_imu_camera) {
    if (!std::isfinite(config_.translation_threshold_m) || config_.translation_threshold_m < 0 ||
        !std::isfinite(config_.rotation_threshold_deg) || config_.rotation_threshold_deg < 0 ||
        config_.rotation_threshold_deg > 180 || config_.max_interval_ns <= 0) {
        throw std::invalid_argument("Invalid keyframe selection thresholds");
    }
    checked_rotation(T_imu_camera_);
}

KeyframeSelector::~KeyframeSelector() = default;

bool KeyframeSelector::should_select(const NavState& reference, const NavState& current) const {
    if (current.timestamp_ns <= reference.timestamp_ns || current.frame_id == reference.frame_id) {
        throw std::invalid_argument("Keyframe candidate must be a distinct later frame");
    }
    checked_rotation(reference.T_world_imu);
    checked_rotation(current.T_world_imu);
    const auto previous_camera = reference.T_world_imu * T_imu_camera_;
    const auto current_camera = current.T_world_imu * T_imu_camera_;
    const auto relative_rotation = checked_rotation(previous_camera).t() * checked_rotation(current_camera);
    const double trace = relative_rotation(0, 0) + relative_rotation(1, 1) + relative_rotation(2, 2);
    const double cosine = std::clamp((trace - 1.0) * 0.5, -1.0, 1.0);
    const double angle_degrees = std::acos(cosine) * 180.0 / std::acos(-1.0);
    const cv::Vec3d translation(current_camera(0, 3) - previous_camera(0, 3),
                                current_camera(1, 3) - previous_camera(1, 3),
                                current_camera(2, 3) - previous_camera(2, 3));
    const long double elapsed_ns = static_cast<long double>(current.timestamp_ns) - reference.timestamp_ns;
    return cv::norm(translation) > config_.translation_threshold_m ||
           angle_degrees > config_.rotation_threshold_deg || elapsed_ns > config_.max_interval_ns;
}

}  // namespace tinynav::frontend
