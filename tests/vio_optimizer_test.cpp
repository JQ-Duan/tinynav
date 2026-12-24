#include "frontend/vio/window_optimizer.hpp"

#include <opencv2/calib3d.hpp>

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

cv::Matx44d pose(double yaw, cv::Vec3d translation) {
    cv::Matx44d result = cv::Matx44d::eye();
    result(0, 0) = std::cos(yaw);
    result(0, 1) = -std::sin(yaw);
    result(1, 0) = std::sin(yaw);
    result(1, 1) = std::cos(yaw);
    for (int i = 0; i < 3; ++i) result(i, 3) = translation[i];
    return result;
}

struct Scene {
    VioConfig config;
    WindowData window;
    std::vector<FeatureTrack> tracks;
    std::vector<NavState> truth;
};

Scene scene(bool moving, bool nonidentity_extrinsic) {
    Scene data;
    data.config.T_imu_camera = nonidentity_extrinsic ?
        pose(0.35, cv::Vec3d(0.4, -0.1, 0.02)) : cv::Matx44d::eye();
    data.config.optimizer.max_iterations = moving ? 20 : 3;
    data.config.imu_noise.accel_noise_density = 0.02;
    data.config.imu_noise.gyro_noise_density = 0.002;
    const cv::Vec3d velocity = moving ? cv::Vec3d(0.25, 0.07, 0) : cv::Vec3d();
    const double omega = moving ? 1.0 : 0.0;
    const ImuBias bias{cv::Vec3d(0.03, -0.02, 0.04), cv::Vec3d(0.002, -0.001, 0.005)};
    constexpr std::size_t point_count = 32;
    const cv::Matx33d k(400, 0, 320, 0, 410, 240, 0, 0, 1);
    std::vector<cv::Vec3d> landmarks;
    for (std::size_t i = 0; i < point_count; ++i) {
        landmarks.emplace_back(-0.9 + 0.27 * static_cast<double>(i % 8),
                               -0.6 + 0.35 * static_cast<double>(i / 8),
                               3.5 + 0.17 * static_cast<double>((i * 7) % 9));
    }
    data.tracks.resize(point_count);
    for (std::size_t index = 0; index < 3; ++index) {
        const double t = 0.2 * static_cast<double>(index);
        WindowFrame frame;
        frame.state.frame_id = 100 + index;
        frame.state.timestamp_ns = 1'000'000'000 + static_cast<TimestampNs>(index) * 200'000'000;
        frame.state.T_world_imu = pose(omega * t, velocity * t);
        frame.state.velocity_world_mps = velocity;
        frame.state.bias = bias;
        data.truth.push_back(frame.state);
        frame.features.frame_id = frame.state.frame_id;
        frame.features.timestamp_ns = frame.state.timestamp_ns;
        frame.features.image_size = cv::Size(640, 480);
        frame.features.intrinsics = k;
        frame.features.valid.assign(point_count, 1);
        frame.features.descriptors = cv::Mat::ones(static_cast<int>(point_count), 4, CV_32F);
        frame.calibration.width = 640;
        frame.calibration.height = 480;
        frame.calibration.left_intrinsics = frame.calibration.right_intrinsics = k;
        frame.calibration.baseline_m = 0.12;
        frame.depth_meters = cv::Mat(480, 640, CV_32F,
                                      cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
        frame.depth_valid_mask = cv::Mat::zeros(480, 640, CV_8U);
        const cv::Matx44d camera_from_world = (frame.state.T_world_imu * *data.config.T_imu_camera).inv();
        for (std::size_t i = 0; i < point_count; ++i) {
            const auto point = camera_from_world * cv::Vec4d(landmarks[i][0], landmarks[i][1], landmarks[i][2], 1);
            const cv::Point2f pixel(static_cast<float>(400 * point[0] / point[2] + 320),
                                    static_cast<float>(410 * point[1] / point[2] + 240));
            CHECK(pixel.x >= 0 && pixel.x < 640 && pixel.y >= 0 && pixel.y < 480);
            const auto depth = static_cast<float>(point[2]);
            frame.features.keypoints.push_back(pixel);
            frame.depth_meters.at<float>(static_cast<int>(pixel.y), static_cast<int>(pixel.x)) = depth;
            frame.depth_valid_mask.at<std::uint8_t>(static_cast<int>(pixel.y), static_cast<int>(pixel.x)) = 255;
            data.tracks[i].observations.push_back({frame.state.frame_id, i, pixel, depth});
        }
        if (moving && index != 0) {
            frame.state.T_world_imu(0, 3) += 0.015 * static_cast<double>(index);
            frame.state.T_world_imu(1, 3) -= 0.01 * static_cast<double>(index);
            frame.state.velocity_world_mps[0] += 0.04;
        }
        data.window.frames.push_back(std::move(frame));
    }
    for (std::size_t index = 0; index + 1 < data.window.frames.size(); ++index) {
        ImuEdge edge;
        edge.from_frame_id = data.truth[index].frame_id;
        edge.to_frame_id = data.truth[index + 1].frame_id;
        for (TimestampNs stamp = data.truth[index].timestamp_ns;
             stamp <= data.truth[index + 1].timestamp_ns; stamp += 5'000'000) {
            PreparedImuSample sample;
            sample.timestamp_ns = stamp;
            sample.acceleration_mps2 = {bias.accelerometer_mps2[0], bias.accelerometer_mps2[1],
                                       9.81 + bias.accelerometer_mps2[2]};
            sample.angular_velocity_radps = {bias.gyroscope_radps[0], bias.gyroscope_radps[1],
                                            omega + bias.gyroscope_radps[2]};
            edge.samples.push_back(sample);
        }
        data.window.imu_edges.push_back(std::move(edge));
    }
    return data;
}

void verify_solution(const Scene& data, const OptimizationResult& result, double tolerance) {
    if (result.status != OptimizationStatus::Ready) throw std::runtime_error("Optimization failed: " + result.detail);
    CHECK(result.states.size() == data.truth.size());
    CHECK(result.statistics.frame_count == 3);
    CHECK(result.statistics.track_count == 32);
    CHECK(result.statistics.factor_count == 36);
    CHECK(std::isfinite(result.statistics.final_error));
    CHECK(result.statistics.final_error <= result.statistics.initial_error + 1e-7);
    for (std::size_t i = 0; i < result.states.size(); ++i) {
        const auto& state = result.states[i];
        CHECK(state.frame_id == data.truth[i].frame_id);
        CHECK(state.timestamp_ns == data.truth[i].timestamp_ns);
        CHECK(cv::norm(cv::Mat(state.T_world_imu - data.truth[i].T_world_imu)) < tolerance);
        CHECK(cv::norm(state.velocity_world_mps - data.truth[i].velocity_world_mps) < tolerance);
        CHECK(cv::norm(state.bias.accelerometer_mps2 - data.truth[i].bias.accelerometer_mps2) < tolerance);
        CHECK(cv::norm(state.bias.gyroscope_radps - data.truth[i].bias.gyroscope_radps) < tolerance);
    }
}

void test_static_bias() {
    const auto data = scene(false, false);
    const auto result = WindowOptimizer(data.config).optimize(data.window, data.tracks);
    verify_solution(data, result, 1e-4);
}

void test_motion_and_extrinsic() {
    const auto data = scene(true, true);
    const auto initial_pose = data.window.frames.back().state.T_world_imu;
    const auto result = WindowOptimizer(data.config).optimize(data.window, data.tracks);
    verify_solution(data, result, 5e-4);
    CHECK(result.statistics.final_error < result.statistics.initial_error * 0.01);
    CHECK(data.window.frames.back().state.T_world_imu == initial_pose);
}

void test_missing_information() {
    auto data = scene(false, false);
    WindowOptimizer optimizer(data.config);
    auto result = optimizer.optimize(data.window, {});
    CHECK(result.status == OptimizationStatus::InsufficientTracks && result.states.empty());
    data.window.imu_edges[0].samples.clear();
    result = optimizer.optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::ImuUnavailable && result.states.empty());
    data = scene(false, false);
    data.window.imu_edges[0].to_frame_id = 999;
    result = optimizer.optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::InvalidInput && result.states.empty());
}

void test_invalid_observations() {
    auto data = scene(false, false);
    WindowOptimizer optimizer(data.config);
    data.tracks[1].observations[0] = data.tracks[0].observations[0];
    auto result = optimizer.optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::InvalidInput && result.states.empty());
    data = scene(false, false);
    data.tracks[0].observations[0].depth_m += 0.5;
    result = optimizer.optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::InvalidInput && result.states.empty());
    data = scene(false, false);
    data.window.frames[1].state.T_world_imu(0, 0) = 2;
    result = optimizer.optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::InvalidInput && result.states.empty());
    data = scene(false, false);
    data.window.frames[1].state.bias.gyroscope_radps[0] = 1;
    result = optimizer.optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::InvalidInput && result.states.empty());
}

void test_configuration_and_coverage() {
    auto data = scene(false, false);
    auto invalid = data.config;
    invalid.T_imu_camera.reset();
    bool threw = false;
    try { const WindowOptimizer optimizer(invalid); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    data.config.max_imu_gap_ns = 4'000'000;
    auto result = WindowOptimizer(data.config).optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::ImuUnavailable && result.states.empty());
    data = scene(false, false);
    data.window.imu_edges[0].samples.erase(data.window.imu_edges[0].samples.begin());
    result = WindowOptimizer(data.config).optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::ImuUnavailable && result.states.empty());
}

void test_latest_frame_visual_coverage() {
    auto data = scene(false, false);
    // Older frames still share all 32 tracks, but none observes the candidate.
    for (auto& track : data.tracks) track.observations.pop_back();
    auto result = WindowOptimizer(data.config).optimize(data.window, data.tracks);
    CHECK(result.statistics.track_count == 32);
    CHECK(result.status == OptimizationStatus::InsufficientTracks && result.states.empty());
    // Merely having one current observation also cannot satisfy min_tracks.
    const auto complete = scene(false, false);
    data.tracks.front() = complete.tracks.front();
    result = WindowOptimizer(data.config).optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::InsufficientTracks && result.states.empty());
}

void test_bias_jump_limits() {
    auto data = scene(false, false);
    data.config.optimizer.max_iterations = 10;
    data.window.frames.back().state.bias.gyroscope_radps[0] += 0.2;
    data.config.optimizer.max_gyro_bias_change_radps = 0.3;
    auto result = WindowOptimizer(data.config).optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::Ready);
    CHECK(cv::norm(result.states.back().bias.gyroscope_radps -
                   data.window.frames.back().state.bias.gyroscope_radps) > 0.1);
    data.config.optimizer.max_gyro_bias_change_radps = 0.05;
    result = WindowOptimizer(data.config).optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::Failed && result.states.empty());
    CHECK(result.detail.find("per-solve limit") != std::string::npos);

    data = scene(false, false);
    data.config.optimizer.max_iterations = 10;
    data.window.frames.back().state.bias.accelerometer_mps2[0] += 0.8;
    data.config.optimizer.max_accel_bias_change_mps2 = 1.0;
    result = WindowOptimizer(data.config).optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::Ready);
    CHECK(cv::norm(result.states.back().bias.accelerometer_mps2 -
                   data.window.frames.back().state.bias.accelerometer_mps2) > 0.6);
    data.config.optimizer.max_accel_bias_change_mps2 = 0.5;
    result = WindowOptimizer(data.config).optimize(data.window, data.tracks);
    CHECK(result.status == OptimizationStatus::Failed && result.states.empty());
    CHECK(result.detail.find("per-solve limit") != std::string::npos);

    data.config.optimizer.max_accel_bias_change_mps2 = 0;
    bool threw = false;
    try { const WindowOptimizer optimizer(data.config); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

}  // namespace

int main() {
    try {
        test_static_bias();
        test_motion_and_extrinsic();
        test_missing_information();
        test_invalid_observations();
        test_configuration_and_coverage();
        test_latest_frame_visual_coverage();
        test_bias_jump_limits();
        std::cout << "VIO optimizer: 7 groups passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
