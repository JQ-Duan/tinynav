#include "frontend/vio/initializer.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tinynav::frontend {
namespace {

bool positive(double value) { return std::isfinite(value) && value > 0; }

cv::Vec3d vector_of(const std::array<double, 3>& value) {
    return {value[0], value[1], value[2]};
}

bool finite_sample(const PreparedImuSample& sample) {
    for (const auto value : sample.acceleration_mps2) if (!std::isfinite(value)) return false;
    for (const auto value : sample.angular_velocity_radps) if (!std::isfinite(value)) return false;
    return true;
}

}  // namespace

Initializer::Initializer(InitializerConfig config, double gravity_mps2)
    : config_(config), gravity_mps2_(gravity_mps2) {
    if (config_.min_samples < 2 || config_.max_samples < config_.min_samples ||
        config_.min_duration_ns <= 0 || config_.max_sample_gap_ns <= 0 ||
        config_.max_sample_age_ns < 0 || !positive(gravity_mps2_) ||
        !positive(config_.max_accel_std_mps2) || !positive(config_.max_gyro_std_radps) ||
        !positive(config_.max_mean_gyro_radps) || !positive(config_.gravity_magnitude_tolerance_mps2)) {
        throw std::invalid_argument("Invalid stationary IMU initialization configuration");
    }
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(config_.initial_bias.accelerometer_mps2[axis]) ||
            !std::isfinite(config_.initial_bias.gyroscope_radps[axis])) {
            throw std::invalid_argument("Non-finite initial IMU bias");
        }
    }
}

Initializer::~Initializer() = default;

InitializationSampleStatus Initializer::add(const PreparedImuSample& sample) {
    if (!finite_sample(sample)) return InitializationSampleStatus::InvalidSample;
    if (!samples_.empty()) {
        if (sample.timestamp_ns == samples_.back().timestamp_ns) return InitializationSampleStatus::Duplicate;
        if (sample.timestamp_ns < samples_.back().timestamp_ns) return InitializationSampleStatus::OutOfOrder;
    }
    samples_.push_back(sample);
    while (samples_.size() > config_.max_samples) samples_.pop_front();
    return InitializationSampleStatus::Accepted;
}

InitializationResult Initializer::initialize(TimestampNs frame_time_ns) const {
    // Never use measurements from after the image timestamp to initialize it.
    const auto end = std::upper_bound(samples_.begin(), samples_.end(), frame_time_ns,
        [](TimestampNs time, const auto& sample) { return time < sample.timestamp_ns; });
    if (end == samples_.begin()) return {InitializationStatus::WaitingForData, {}, "No IMU at/before this image"};
    const auto newest = std::prev(end);
    if (static_cast<long double>(frame_time_ns) - newest->timestamp_ns > config_.max_sample_age_ns) {
        return {InitializationStatus::WaitingForData, {}, "Latest startup IMU is too old for this image"};
    }
    // Shortest suffix satisfying duration and count lets a device recover from
    // startup motion without retaining that motion in every future average.
    auto begin = newest;
    std::size_t count = 1;
    while (begin != samples_.begin() && (count < config_.min_samples ||
           static_cast<long double>(newest->timestamp_ns) - begin->timestamp_ns < config_.min_duration_ns)) {
        --begin;
        ++count;
    }
    if (count < config_.min_samples ||
        static_cast<long double>(newest->timestamp_ns) - begin->timestamp_ns < config_.min_duration_ns) {
        return {InitializationStatus::WaitingForData, {}, "Collecting stationary startup IMU samples"};
    }
    cv::Vec3d mean_accel{}, mean_gyro{}, accel_m2{}, gyro_m2{};
    std::size_t n = 0;
    for (auto it = begin; it != end; ++it) {
        if (it != begin && static_cast<long double>(it->timestamp_ns) - std::prev(it)->timestamp_ns > config_.max_sample_gap_ns) {
            return {InitializationStatus::InvalidData, {}, "Startup IMU contains a sampling gap"};
        }
        ++n;
        const auto acceleration = vector_of(it->acceleration_mps2);
        const auto angular_velocity = vector_of(it->angular_velocity_radps);
        const auto da = acceleration - mean_accel;
        const auto dg = angular_velocity - mean_gyro;
        mean_accel += da / static_cast<double>(n);
        mean_gyro += dg / static_cast<double>(n);
        for (int axis = 0; axis < 3; ++axis) {
            accel_m2[axis] += da[axis] * (acceleration[axis] - mean_accel[axis]);
            gyro_m2[axis] += dg[axis] * (angular_velocity[axis] - mean_gyro[axis]);
        }
    }
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(mean_accel[axis]) || !std::isfinite(mean_gyro[axis]) ||
            !std::isfinite(accel_m2[axis]) || !std::isfinite(gyro_m2[axis])) {
            return {InitializationStatus::InvalidData, {}, "Startup IMU statistics overflowed"};
        }
        const auto accel_std = std::sqrt(std::max(0.0, accel_m2[axis] / static_cast<double>(n - 1)));
        const auto gyro_std = std::sqrt(std::max(0.0, gyro_m2[axis] / static_cast<double>(n - 1)));
        if (!std::isfinite(accel_std) || !std::isfinite(gyro_std) ||
            accel_std > config_.max_accel_std_mps2 || gyro_std > config_.max_gyro_std_radps) {
            return {InitializationStatus::MotionDetected, {}, "Keep the IMU stationary during initialization"};
        }
    }
    const auto specific_force = mean_accel - config_.initial_bias.accelerometer_mps2;
    const double magnitude = cv::norm(specific_force);
    const double mean_gyro_magnitude = cv::norm(mean_gyro - config_.initial_bias.gyroscope_radps);
    if (!std::isfinite(magnitude) || magnitude <= 0 ||
        !std::isfinite(mean_gyro_magnitude) ||
        std::abs(magnitude - gravity_mps2_) > config_.gravity_magnitude_tolerance_mps2 ||
        mean_gyro_magnitude > config_.max_mean_gyro_radps) {
        return {InitializationStatus::MotionDetected, {}, "Startup acceleration/angular rate is incompatible with rest"};
    }
    // Static specific force points against world gravity. Yaw is a local gauge,
    // independent of absolute heading.
    const Eigen::Vector3d force(specific_force[0], specific_force[1], specific_force[2]);
    Eigen::Matrix3d rotation = Eigen::Quaterniond::FromTwoVectors(force, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const double yaw = std::atan2(rotation(1, 0), rotation(0, 0)) +
                       (config_.legacy_camera_axes ? CV_PI/2 : 0.);
    rotation = Eigen::AngleAxisd(-yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() * rotation;
    NavState state;
    state.timestamp_ns = frame_time_ns;
    state.bias = config_.initial_bias;
    if (config_.legacy_camera_axes)
        state.bias.accelerometer_mps2 += specific_force * (1. - gravity_mps2_ / magnitude);
    state.bias.gyroscope_radps = mean_gyro;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) state.T_world_imu(row, col) = rotation(row, col);
    }
    return {InitializationStatus::Ready, state, {}};
}

std::size_t Initializer::size() const { return samples_.size(); }

void Initializer::reset() { samples_.clear(); }

}  // namespace tinynav::frontend
