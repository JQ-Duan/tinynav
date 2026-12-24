#include "frontend/vio/imu_preintegrator.hpp"

#include <gtsam/navigation/CombinedImuFactor.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tinynav;
using namespace tinynav::frontend;

void require(bool value, const char* expression, int line) {
    if (!value) throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
}

#define CHECK(expression) require(static_cast<bool>(expression), #expression, __LINE__)

bool near(double actual, double expected, double tolerance = 1e-8) {
    return std::abs(actual - expected) <= tolerance;
}

PreparedImuSample sample(TimestampNs stamp, cv::Vec3d accel = {0, 0, 9.81},
                         cv::Vec3d gyro = {0, 0, 0}) {
    PreparedImuSample result;
    result.timestamp_ns = stamp;
    for (int axis = 0; axis < 3; ++axis) {
        result.acceleration_mps2[static_cast<std::size_t>(axis)] = accel[axis];
        result.angular_velocity_radps[static_cast<std::size_t>(axis)] = gyro[axis];
    }
    return result;
}

std::vector<PreparedImuSample> constant_samples(TimestampNs duration, cv::Vec3d accel,
                                               cv::Vec3d gyro) {
    std::vector<PreparedImuSample> result;
    for (TimestampNs stamp = 0; stamp <= duration; stamp += 10'000'000) result.push_back(sample(stamp, accel, gyro));
    return result;
}

template <class Function>
void invalid_argument(Function function) {
    bool threw = false;
    try { function(); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

void expect_stationary(const NavState& state, const cv::Matx44d& expected) {
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) CHECK(near(state.T_world_imu(row, col), expected(row, col)));
    }
    for (int axis = 0; axis < 3; ++axis) CHECK(near(state.velocity_world_mps[axis], 0));
}

void static_bias_and_gravity() {
    ImuPreintegrator integrator;
    NavState initial;
    initial.frame_id = 17;
    initial.bias.accelerometer_mps2 = cv::Vec3d(0.1, -0.2, 0.05);
    initial.bias.gyroscope_radps = cv::Vec3d(0.01, -0.02, 0.03);
    auto samples = constant_samples(1'000'000'000, initial.bias.accelerometer_mps2 + cv::Vec3d(0, 0, 9.81),
                                    initial.bias.gyroscope_radps);
    const auto before = samples;
    const auto integrated = integrator.integrate(samples, 0, 1'000'000'000, initial.bias);
    CHECK(integrated.status == ImuIntegrationStatus::Ready);
    CHECK(integrated.measurement != nullptr);
    CHECK(integrated.integrated_samples == 100);
    CHECK(near(integrated.measurement->deltaTij(), 1));
    CHECK(near(integrated.measurement->deltaVij().z(), 9.81));
    CHECK(near(integrated.measurement->deltaPij().z(), 4.905));
    CHECK(integrated.measurement->preintMeasCov().allFinite());
    const auto predicted = integrator.predict(initial, integrated);
    CHECK(predicted.frame_id == initial.frame_id);
    CHECK(predicted.timestamp_ns == 1'000'000'000);
    expect_stationary(predicted, cv::Matx44d::eye());
    for (std::size_t i = 0; i < samples.size(); ++i) {
        CHECK(samples[i].acceleration_mps2 == before[i].acceleration_mps2);
        CHECK(samples[i].angular_velocity_radps == before[i].angular_velocity_radps);
    }
    samples.clear();
    expect_stationary(integrator.predict(initial, integrated), cv::Matx44d::eye());

    // IMU axes need not coincide with world axes. No camera rotation is applied.
    NavState tilted;
    tilted.T_world_imu = cv::Matx44d(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1);
    const auto tilted_samples = constant_samples(1'000'000'000, {0, 9.81, 0}, {0, 0, 0});
    const auto tilt_pim = integrator.integrate(tilted_samples, 0, 1'000'000'000, {});
    expect_stationary(integrator.predict(tilted, tilt_pim), tilted.T_world_imu);
}

void known_motion() {
    ImuPreintegrator integrator;
    const auto rotating = constant_samples(1'000'000'000, {0, 0, 9.81}, {0, 0, 0.4});
    const auto result = integrator.integrate(rotating, 0, 1'000'000'000, {});
    CHECK(result.status == ImuIntegrationStatus::Ready);
    const auto predicted = integrator.predict(NavState{}, result);
    CHECK(near(predicted.T_world_imu(0, 0), std::cos(0.4)));
    CHECK(near(predicted.T_world_imu(0, 1), -std::sin(0.4)));
    CHECK(near(predicted.T_world_imu(1, 0), std::sin(0.4)));
    for (int axis = 0; axis < 3; ++axis) CHECK(near(predicted.T_world_imu(axis, 3), 0));

    NavState initial;
    initial.velocity_world_mps = {1, -0.5, 0.2};
    initial.T_world_imu(0, 3) = 3;
    initial.T_world_imu(1, 3) = 4;
    initial.T_world_imu(2, 3) = 5;
    const auto accelerating = constant_samples(1'500'000'000, {2, 0, 9.81}, {0, 0, 0});
    const auto accelerated = integrator.predict(initial, integrator.integrate(accelerating, 0, 1'500'000'000, {}));
    CHECK(near(accelerated.velocity_world_mps[0], 4));
    CHECK(near(accelerated.velocity_world_mps[1], -0.5));
    CHECK(near(accelerated.velocity_world_mps[2], 0.2));
    CHECK(near(accelerated.T_world_imu(0, 3), 6.75));
    CHECK(near(accelerated.T_world_imu(1, 3), 3.25));
    CHECK(near(accelerated.T_world_imu(2, 3), 5.3));
}

void endpoint_rules() {
    ImuPreintegrator integrator;
    const std::vector<PreparedImuSample> samples{
        sample(0, {0, 0, 9.81}, {0, 0, 0.0}),
        sample(400'000'000, {0, 0, 9.81}, {0, 0, 0.2}),
        sample(800'000'000, {0, 0, 9.81}, {0, 0, 0.4}),
        sample(1'200'000'000, {0, 0, 9.81}, {0, 0, 0.6})};
    NavState initial;
    initial.timestamp_ns = 200'000'000;
    const auto whole = integrator.integrate(samples, initial.timestamp_ns, 1'000'000'000, {});
    CHECK(whole.status == ImuIntegrationStatus::Ready);
    CHECK(whole.integrated_samples == 3);
    CHECK(near(whole.measurement->deltaTij(), 0.8));
    const auto predicted = integrator.predict(initial, whole);
    // 0.2*0.2 + 0.4*0.4 + 0.2*0.6 = 0.32 rad, including a clipped tail.
    CHECK(near(predicted.T_world_imu(0, 0), std::cos(0.32)));
    CHECK(near(predicted.T_world_imu(1, 0), std::sin(0.32)));
    const auto first = integrator.integrate(samples, 200'000'000, 400'000'000, {});
    const auto second = integrator.integrate(samples, 400'000'000, 1'000'000'000, {});
    const auto split = integrator.predict(integrator.predict(initial, first), second);
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) CHECK(near(split.T_world_imu(row, col), predicted.T_world_imu(row, col)));
    }
    const auto zero = integrator.integrate(samples, initial.timestamp_ns, initial.timestamp_ns, {});
    CHECK(zero.status == ImuIntegrationStatus::Ready);
    CHECK(zero.integrated_samples == 0);
    expect_stationary(integrator.predict(initial, zero), cv::Matx44d::eye());
}

void coverage_gaps_and_order() {
    const auto samples = constant_samples(1'000'000'000, {0, 0, 9.81}, {0, 0, 0});
    ImuPreintegrator integrator;
    CHECK(integrator.integrate({}, 0, 1, {}).status == ImuIntegrationStatus::MissingCoverage);
    CHECK(integrator.integrate(samples, -1, 10, {}).status == ImuIntegrationStatus::MissingCoverage);
    CHECK(integrator.integrate(samples, 0, 1'000'000'001, {}).status == ImuIntegrationStatus::MissingCoverage);
    CHECK(integrator.integrate(samples, 1, 0, {}).status == ImuIntegrationStatus::InvalidInput);
    ImuPreintegrator strict({}, 9.81, 9'999'999);
    CHECK(strict.integrate(samples, 0, 1'000'000'000, {}).status == ImuIntegrationStatus::GapTooLarge);
    ImuPreintegrator exact({}, 9.81, 10'000'000);
    CHECK(exact.integrate(samples, 0, 1'000'000'000, {}).status == ImuIntegrationStatus::Ready);
    const std::vector<PreparedImuSample> extra{sample(-10'000'000'000), sample(0), sample(100'000'000),
                                               sample(200'000'000), sample(10'000'000'000)};
    ImuPreintegrator bounded({}, 9.81, 150'000'000);
    CHECK(bounded.integrate(extra, 0, 200'000'000, {}).status == ImuIntegrationStatus::Ready);

    auto invalid = samples;
    invalid[10].timestamp_ns = invalid[9].timestamp_ns;
    CHECK(integrator.integrate(invalid, 0, 1'000'000'000, {}).status == ImuIntegrationStatus::InvalidInput);
    invalid[10].timestamp_ns = 0;
    CHECK(integrator.integrate(invalid, 0, 1'000'000'000, {}).status == ImuIntegrationStatus::InvalidInput);
    invalid = samples;
    invalid[10].acceleration_mps2[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(integrator.integrate(invalid, 0, 1'000'000'000, {}).status == ImuIntegrationStatus::InvalidInput);
    invalid = samples;
    invalid[10].angular_velocity_radps[2] = std::numeric_limits<double>::infinity();
    CHECK(integrator.integrate(invalid, 0, 1'000'000'000, {}).status == ImuIntegrationStatus::InvalidInput);
    ImuBias bad_bias;
    bad_bias.gyroscope_radps[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(integrator.integrate(samples, 0, 1'000'000'000, bad_bias).status == ImuIntegrationStatus::InvalidInput);
}

void invalid_configuration_and_prediction() {
    invalid_argument([] { ImuPreintegrator({}, 0); });
    invalid_argument([] { ImuPreintegrator({}, 9.81, 0); });
    invalid_argument([] { ImuNoiseConfig config; config.gyro_noise_density = 0; ImuPreintegrator integrator(config); });
    invalid_argument([] { ImuNoiseConfig config; config.accel_noise_density = std::numeric_limits<double>::max(); ImuPreintegrator integrator(config); });
    ImuPreintegrator integrator;
    const auto samples = constant_samples(1'000'000'000, {0, 0, 9.81}, {0, 0, 0});
    auto result = integrator.integrate(samples, 0, 1'000'000'000, {});
    invalid_argument([&] { integrator.predict({}, PreintegrationResult{}); });
    NavState state;
    state.timestamp_ns = 1;
    invalid_argument([&] { integrator.predict(state, result); });
    state = NavState{};
    state.T_world_imu(0, 0) = -1;
    invalid_argument([&] { integrator.predict(state, result); });
    state.T_world_imu(0, 0) = std::numeric_limits<double>::max();
    invalid_argument([&] { integrator.predict(state, result); });
    state = NavState{};
    state.velocity_world_mps[0] = std::numeric_limits<double>::infinity();
    invalid_argument([&] { integrator.predict(state, result); });
    result.measurement->integrateMeasurement({0, 0, 9.81}, {0, 0, 0}, 0.01);
    invalid_argument([&] { integrator.predict({}, result); });
}

void large_timestamps() {
    ImuPreintegrator integrator;
    const TimestampNs maximum = std::numeric_limits<TimestampNs>::max();
    const TimestampNs minimum = std::numeric_limits<TimestampNs>::min();
    for (const auto start : {maximum - 1'000'000'000, minimum}) {
        const auto end = start + 1'000'000'000;
        const std::vector<PreparedImuSample> samples{sample(start), sample(end)};
        NavState state;
        state.timestamp_ns = start;
        const auto result = integrator.integrate(samples, start, end, {});
        CHECK(result.status == ImuIntegrationStatus::Ready);
        CHECK(near(result.measurement->deltaTij(), 1));
        expect_stationary(integrator.predict(state, result), cv::Matx44d::eye());
    }
    ImuPreintegrator limited({}, 9.81, 10);
    const auto huge = limited.integrate({sample(minimum), sample(maximum)}, minimum, maximum, {});
    CHECK(huge.status == ImuIntegrationStatus::GapTooLarge);
}

}  // namespace

int main() {
    try {
        static_bias_and_gravity();
        known_motion();
        endpoint_rules();
        coverage_gaps_and_order();
        invalid_configuration_and_prediction();
        large_timestamps();
        std::cout << "6 IMU preintegration test groups passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "IMU preintegration test failed: " << error.what() << '\n';
        return 1;
    }
}
