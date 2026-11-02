#include "frontend/vio/imu_preintegrator.hpp"

#include <gtsam/geometry/Pose3.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/navigation/NavState.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace tinynav::frontend {
namespace {

double variance(double sigma) {
    const double value = sigma * sigma;
    if (!std::isfinite(sigma) || sigma <= 0 || !std::isfinite(value) || value <= 0) {
        throw std::invalid_argument("IMU noise sigmas must have finite positive variances");
    }
    return value;
}

bool finite_bias(const ImuBias& bias) {
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(bias.accelerometer_mps2[axis]) ||
            !std::isfinite(bias.gyroscope_radps[axis])) return false;
    }
    return true;
}

bool finite_sample(const PreparedImuSample& sample) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(sample.acceleration_mps2[axis]) ||
            !std::isfinite(sample.angular_velocity_radps[axis])) return false;
    }
    return true;
}

gtsam::imuBias::ConstantBias native_bias(const ImuBias& bias) {
    return gtsam::imuBias::ConstantBias(
        gtsam::Vector3(bias.accelerometer_mps2[0], bias.accelerometer_mps2[1], bias.accelerometer_mps2[2]),
        gtsam::Vector3(bias.gyroscope_radps[0], bias.gyroscope_radps[1], bias.gyroscope_radps[2]));
}

double seconds(TimestampNs start, TimestampNs end) {
    // Convert before subtraction to avoid signed overflow at extreme stamps.
    return static_cast<double>((static_cast<long double>(end) -
                                static_cast<long double>(start)) * 1e-9L);
}

gtsam::Pose3 native_pose(const cv::Matx44d& transform) {
    for (const auto value : transform.val) {
        if (!std::isfinite(value)) throw std::invalid_argument("Non-finite navigation pose");
    }
    gtsam::Matrix3 rotation;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) rotation(row, col) = transform(row, col);
        if (std::abs(transform(3, row)) > 1e-9) throw std::invalid_argument("Invalid homogeneous pose");
    }
    const double rotation_error = (rotation.transpose() * rotation - gtsam::Matrix3::Identity()).norm();
    const double determinant = rotation.determinant();
    if (std::abs(transform(3, 3) - 1) > 1e-9 || !std::isfinite(rotation_error) ||
        rotation_error > 1e-6 || !std::isfinite(determinant) || std::abs(determinant - 1) > 1e-6) {
        throw std::invalid_argument("Navigation pose must contain a proper rotation");
    }
    return gtsam::Pose3(gtsam::Rot3(rotation), gtsam::Point3(transform(0, 3), transform(1, 3), transform(2, 3)));
}

}  // namespace

ImuPreintegrator::ImuPreintegrator(ImuNoiseConfig noise, double gravity_mps2,
                                   std::optional<TimestampNs> max_gap_ns)
    : noise_(noise), gravity_mps2_(gravity_mps2), max_gap_ns_(max_gap_ns) {
    variance(noise_.accel_noise_density);
    variance(noise_.gyro_noise_density);
    variance(noise_.accel_bias_random_walk);
    variance(noise_.gyro_bias_random_walk);
    variance(noise_.integration_sigma);
    variance(noise_.bias_integration_sigma);
    if (!std::isfinite(gravity_mps2_) || gravity_mps2_ <= 0 ||
        (max_gap_ns_ && *max_gap_ns_ <= 0)) {
        throw std::invalid_argument("Gravity and optional IMU gap limit must be positive");
    }
}

ImuPreintegrator::~ImuPreintegrator() = default;

PreintegrationResult ImuPreintegrator::integrate(const std::vector<PreparedImuSample>& samples,
                                                TimestampNs start, TimestampNs end,
                                                const ImuBias& bias) const {
    PreintegrationResult result;
    result.start_ns = start;
    result.end_ns = end;
    if (end < start || !finite_bias(bias)) {
        result.detail = "Invalid IMU integration interval or bias";
        return result;
    }
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (!finite_sample(samples[i]) || (i > 0 && samples[i].timestamp_ns <= samples[i - 1].timestamp_ns)) {
            result.detail = "IMU samples must be finite and strictly ordered";
            return result;
        }
    }
    if (samples.empty() || samples.front().timestamp_ns > start || samples.back().timestamp_ns < end) {
        result.status = ImuIntegrationStatus::MissingCoverage;
        result.detail = "IMU samples must bracket the complete integration interval";
        return result;
    }
    if (max_gap_ns_ && start < end) {
        for (std::size_t i = 1; i < samples.size(); ++i) {
            if (samples[i].timestamp_ns <= start || samples[i - 1].timestamp_ns >= end) continue;
            const long double gap = static_cast<long double>(samples[i].timestamp_ns) -
                                    static_cast<long double>(samples[i - 1].timestamp_ns);
            if (gap > static_cast<long double>(*max_gap_ns_)) {
                result.status = ImuIntegrationStatus::GapTooLarge;
                result.detail = "An IMU sample gap exceeds the configured limit";
                return result;
            }
        }
    }
    try {
        auto params = gtsam::PreintegrationCombinedParams::MakeSharedU(gravity_mps2_);
        params->setAccelerometerCovariance(gtsam::Matrix3::Identity() * variance(noise_.accel_noise_density));
        params->setGyroscopeCovariance(gtsam::Matrix3::Identity() * variance(noise_.gyro_noise_density));
        params->setIntegrationCovariance(gtsam::Matrix3::Identity() * variance(noise_.integration_sigma));
        params->setBiasAccCovariance(gtsam::Matrix3::Identity() * variance(noise_.accel_bias_random_walk));
        params->setBiasOmegaCovariance(gtsam::Matrix3::Identity() * variance(noise_.gyro_bias_random_walk));
        params->setBiasAccOmegaInit(gtsam::Matrix6::Identity() * variance(noise_.bias_integration_sigma));
        auto measurement = std::make_shared<gtsam::PreintegratedCombinedMeasurements>(params, native_bias(bias));
        auto next = std::upper_bound(samples.begin(), samples.end(), start,
                                    [](TimestampNs stamp, const PreparedImuSample& sample) {
                                        return stamp < sample.timestamp_ns;
                                    });
        TimestampNs cursor = start;
        while (cursor < end) {
            // Complete coverage and ordering above guarantee this sample exists.
            const TimestampNs stop = std::min(end, next->timestamp_ns);
            const double dt = seconds(cursor, stop);
            const auto& a = next->acceleration_mps2;
            const auto& w = next->angular_velocity_radps;
            measurement->integrateMeasurement(gtsam::Vector3(a[0], a[1], a[2]),
                                              gtsam::Vector3(w[0], w[1], w[2]), dt);
            ++result.integrated_samples;
            cursor = stop;
            ++next;
        }
        if (!std::isfinite(measurement->deltaTij()) || !measurement->deltaPij().allFinite() ||
            !measurement->deltaVij().allFinite() || !measurement->deltaRij().matrix().allFinite() ||
            !measurement->preintMeasCov().allFinite()) {
            result.integrated_samples = 0;
            result.detail = "IMU integration produced non-finite values";
            return result;
        }
        result.measurement = std::move(measurement);
        result.status = ImuIntegrationStatus::Ready;
    } catch (const std::exception& error) {
        result.integrated_samples = 0;
        result.detail = error.what();
    }
    return result;
}

NavState ImuPreintegrator::predict(const NavState& state, const PreintegrationResult& result) const {
    if (result.status != ImuIntegrationStatus::Ready || !result.measurement ||
        result.start_ns != state.timestamp_ns || result.end_ns < result.start_ns || !finite_bias(state.bias)) {
        throw std::invalid_argument("Invalid prediction state or IMU result");
    }
    const double dt = seconds(result.start_ns, result.end_ns);
    if (!std::isfinite(result.measurement->deltaTij()) ||
        std::abs(result.measurement->deltaTij() - dt) > std::max(1e-12, dt * 1e-9)) {
        throw std::invalid_argument("IMU preintegration duration does not match its timestamps");
    }
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(state.velocity_world_mps[axis])) throw std::invalid_argument("Non-finite initial velocity");
    }
    const gtsam::NavState initial(native_pose(state.T_world_imu),
                                  gtsam::Vector3(state.velocity_world_mps[0], state.velocity_world_mps[1], state.velocity_world_mps[2]));
    const auto predicted = result.measurement->predict(initial, native_bias(state.bias));
    const auto pose = predicted.pose().matrix();
    const auto velocity = predicted.velocity();
    if (!pose.allFinite() || !velocity.allFinite()) throw std::invalid_argument("IMU prediction produced non-finite values");
    NavState output = state;
    output.timestamp_ns = result.end_ns;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) output.T_world_imu(row, col) = pose(row, col);
    }
    for (int axis = 0; axis < 3; ++axis) output.velocity_world_mps[axis] = velocity[axis];
    return output;
}

}  // namespace tinynav::frontend
