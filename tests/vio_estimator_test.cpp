#include "frontend/vio/vio_estimator.hpp"

#include <opencv2/calib3d.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using namespace tinynav;
using namespace tinynav::frontend;

void require(bool passed, const char* expression, int line) {
    if (!passed) throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
}
#define CHECK(expression) require(static_cast<bool>(expression), #expression, __LINE__)

constexpr TimestampNs kStart = 1'000'000'000;
constexpr TimestampNs kStep = 100'000'000;

VioConfig configuration() {
    VioConfig config;
    config.T_imu_camera = cv::Matx44d::eye();
    config.imu_frame_id = "imu";
    config.window_capacity = 3;
    config.initializer.initial_bias.accelerometer_mps2 = {0.03, -0.02, 0.01};
    config.keyframe.translation_threshold_m = 10;
    config.keyframe.rotation_threshold_deg = 180;
    config.keyframe.max_interval_ns = 300'000'000;
    return config;
}

PreparedImuSample sample(TimestampNs timestamp) {
    return {timestamp, {0.03, -0.02, 9.82}, {0.002, -0.001, 0.003}};
}

std::vector<PreparedImuSample> interval(TimestampNs start, TimestampNs end) {
    std::vector<PreparedImuSample> samples;
    for (auto time = start; time <= end; time += 5'000'000) samples.push_back(sample(time));
    return samples;
}

void startup(VioEstimator& estimator) {
    for (const auto& imu : interval(0, kStart)) CHECK(estimator.add_imu(imu) == InitializationSampleStatus::Accepted);
}

PreparedFrame frame(std::uint64_t id) {
    PreparedFrame data;
    data.id = id;
    data.timestamp_ns = kStart + static_cast<TimestampNs>(id - 1) * kStep;
    data.first_frame = id == 1;
    data.imu_start_ns = data.first_frame ? data.timestamp_ns : data.timestamp_ns - kStep;
    data.imu_end_ns = data.timestamp_ns;
    data.imu_frame_id = "imu";
    data.imu = interval(data.imu_start_ns, data.timestamp_ns);
    data.left_gray = cv::Mat(480, 640, CV_8UC1, cv::Scalar(128));
    data.right_gray = data.left_gray.clone();
    data.depth_meters = cv::Mat(480, 640, CV_32FC1, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    data.depth_valid_mask = cv::Mat::zeros(480, 640, CV_8UC1);
    data.calibration.width = 640;
    data.calibration.height = 480;
    data.calibration.baseline_m = 0.12;
    data.calibration.left_intrinsics = cv::Matx33d(320, 0, 320, 0, 320, 240, 0, 0, 1);
    data.calibration.right_intrinsics = data.calibration.left_intrinsics;
    data.calibration.left_frame_id = "left";
    data.calibration.right_frame_id = "right";
    for (int i = 0; i < 24; ++i) {
        const int x = 120 + (i % 6) * 65;
        const int y = 100 + (i / 6) * 70;
        data.depth_meters.at<float>(y, x) = 2.0F + static_cast<float>(i % 7) * 0.2F;
        data.depth_valid_mask.at<std::uint8_t>(y, x) = 255;
    }
    return data;
}

VisualResult vision(const PreparedFrame& data, const FeatureSet* reference) {
    FeatureSet features;
    features.frame_id = data.id;
    features.timestamp_ns = data.timestamp_ns;
    features.image_size = data.left_gray.size();
    features.intrinsics = data.calibration.left_intrinsics;
    features.descriptors = cv::Mat(24, 4, CV_32FC1, cv::Scalar(0.5));
    features.valid.assign(24, 1);
    for (int i = 0; i < 24; ++i) features.keypoints.emplace_back(120.0F + static_cast<float>(i % 6) * 65,
                                                              100.0F + static_cast<float>(i / 6) * 70);
    VisualResult result;
    result.current_features = std::move(features);
    result.status = reference ? VisualStatus::Ready : VisualStatus::FeaturesOnly;
    if (reference) {
        result.reference_frame_id = reference->frame_id;
        result.geometry = GeometryResult{};
        result.geometry->status = GeometryStatus::Ready;
        result.geometry->T_reference_current = cv::Matx44d::eye();
        for (std::size_t i = 0; i < 24; ++i) result.geometry->inlier_matches.push_back({i, i, 0.9F});
        result.geometry->inlier_count = result.geometry->inlier_matches.size();
    }
    return result;
}

void initialize(VioEstimator& estimator) {
    startup(estimator);
    const auto first = frame(1);
    const auto result = estimator.process(first, vision(first, nullptr));
    CHECK(result.status == VioStatus::Initialized);
    CHECK(result.accepted && result.keyframe_selected && result.state);
    CHECK(cv::norm(result.state->velocity_world_mps) < 1e-12);
    CHECK(cv::norm(result.state->bias.accelerometer_mps2 - configuration().initializer.initial_bias.accelerometer_mps2) < 1e-12);
    CHECK(cv::norm(result.state->bias.gyroscope_radps - cv::Vec3d(0.002, -0.001, 0.003)) < 1e-12);
}

void initializer_rules() {
    const auto config = configuration();
    Initializer init(config.initializer);
    CHECK(init.initialize(kStart).status == InitializationStatus::WaitingForData);
    for (const auto& imu : interval(0, kStart)) CHECK(init.add(imu) == InitializationSampleStatus::Accepted);
    CHECK(init.add(sample(kStart)) == InitializationSampleStatus::Duplicate);
    CHECK(init.add(sample(kStart - 1)) == InitializationSampleStatus::OutOfOrder);
    CHECK(init.initialize(kStart).status == InitializationStatus::Ready);
    CHECK(init.initialize(kStart + 100'000'000).status == InitializationStatus::WaitingForData);
    CHECK(init.initialize(100).status == InitializationStatus::WaitingForData);
    auto bad = sample(kStart + 1);
    bad.acceleration_mps2[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(init.add(bad) == InitializationSampleStatus::InvalidSample);
    init.reset();
    CHECK(init.size() == 0);
    for (auto imu : interval(0, kStart)) {
        imu.angular_velocity_radps[0] += imu.timestamp_ns % 10'000'000 == 0 ? 0.1 : -0.1;
        init.add(imu);
    }
    CHECK(init.initialize(kStart).status == InitializationStatus::MotionDetected);
    for (const auto& imu : interval(kStart + 5'000'000, kStart * 2 + 5'000'000)) init.add(imu);
    CHECK(init.initialize(kStart * 2 + 5'000'000).status == InitializationStatus::Ready);
    init.reset();
    for (auto imu : interval(0, kStart)) {
        imu.angular_velocity_radps[0] = imu.timestamp_ns % 10'000'000 == 0 ? 1e300 : -1e300;
        init.add(imu);
    }
    CHECK(init.initialize(kStart).status == InitializationStatus::InvalidData);
}

void camera_initialization() {
    InitializerConfig c;
    c.legacy_camera_axes = true;
    Initializer init(c);
    for (auto imu : interval(0,kStart)) {
        imu.acceleration_mps2 = {0,-9.91,0};
        imu.angular_velocity_radps = {0,0,0};
        init.add(imu);
    }
    const auto s = init.initialize(kStart).state.value();
    const auto R = s.T_world_imu.get_minor<3,3>(0,0);
    CHECK(cv::norm(R * cv::Vec3d(0,0,1) - cv::Vec3d(1,0,0)) < 1e-8);
    CHECK(cv::norm(s.bias.accelerometer_mps2 - cv::Vec3d(0,-0.1,0)) < 1e-8);
}

void tilted_initialization() {
    const auto config = configuration();
    Initializer init(config.initializer);
    cv::Matx33d rotation;
    cv::Rodrigues(cv::Vec3d(0.4, -0.2, 0), rotation);
    const auto specific_force = rotation.t() * cv::Vec3d(0, 0, 9.81);
    for (auto imu : interval(0, kStart)) {
        for (int axis = 0; axis < 3; ++axis) imu.acceleration_mps2[static_cast<std::size_t>(axis)] =
            specific_force[axis] + config.initializer.initial_bias.accelerometer_mps2[axis];
        init.add(imu);
    }
    const auto output = init.initialize(kStart);
    CHECK(output.status == InitializationStatus::Ready && output.state);
    cv::Matx33d recovered;
    for (int row = 0; row < 3; ++row) for (int col = 0; col < 3; ++col) recovered(row, col) = output.state->T_world_imu(row, col);
    CHECK(cv::norm(recovered * specific_force - cv::Vec3d(0, 0, 9.81)) < 1e-9);
}

void initialization_requires_visual_data() {
    VioEstimator estimator(configuration());
    const auto first = frame(1);
    auto visual = vision(first, nullptr);
    CHECK(estimator.process(first, visual).status == VioStatus::WaitingForInitialization);
    // One first-frame bracket is not the full startup sample history.
    estimator.reset();
    startup(estimator);
    visual.current_features->valid.assign(24, 0);
    const auto missing = estimator.process(first, visual);
    CHECK(missing.status == VioStatus::WaitingForInitialization && !missing.accepted);
    CHECK(estimator.reference_features() == nullptr);
    const auto ready = estimator.process(first, vision(first, nullptr));
    CHECK(ready.status == VioStatus::Initialized);
}

void window_and_nonkeyframe_intervals() {
    VioEstimator estimator(configuration());
    initialize(estimator);
    for (std::uint64_t id = 2; id <= 13; ++id) {
        const auto data = frame(id);
        const auto result = estimator.process(data, vision(data, estimator.reference_features()));
        if (result.status != VioStatus::Tracking) throw std::runtime_error("tracking failed: " + result.detail);
        CHECK(result.accepted && result.state && result.T_world_camera);
        CHECK(cv::norm(result.state->velocity_world_mps) < 1e-5);
        CHECK(cv::norm(cv::Mat(result.state->T_world_imu - cv::Matx44d::eye())) < 1e-5);
        const bool expected_keyframe = (id - 1) % 4 == 0;
        CHECK(result.keyframe_selected == expected_keyframe);
        CHECK(estimator.window().frames.size() <= 3);
        if (id == 3) CHECK(estimator.reference_features()->frame_id == 1);
        if (id == 5) {
            CHECK(estimator.reference_features()->frame_id == 5);
            const auto& edge = estimator.window().imu_edges.back();
            CHECK(edge.from_frame_id == 1 && edge.to_frame_id == 5);
            CHECK(edge.samples.front().timestamp_ns == kStart);
            CHECK(edge.samples.back().timestamp_ns == kStart + 4 * kStep);
            CHECK(edge.samples.size() == 81);  // Every raw sample, no overlap double-count.
        }
    }
    CHECK(estimator.window().frames.front().state.frame_id == 5);
    CHECK(estimator.window().frames.back().state.frame_id == 13);
}

void rejection_and_visual_recovery() {
    VioEstimator estimator(configuration());
    initialize(estimator);
    auto second = frame(2);
    auto visual = vision(second, estimator.reference_features());
    visual.reference_frame_id = 999;
    auto output = estimator.process(second, visual);
    CHECK(output.status == VioStatus::InvalidInput && !output.accepted);
    CHECK(estimator.latest_state()->frame_id == 1);
    visual = vision(second, estimator.reference_features());
    auto missing = second;
    missing.imu.clear();
    output = estimator.process(missing, visual);
    CHECK(output.status == VioStatus::ImuUnavailable && !output.accepted);
    CHECK(estimator.latest_state()->frame_id == 1);
    visual.status = VisualStatus::GeometryRejected;
    visual.geometry.reset();
    output = estimator.process(second, visual);
    CHECK(output.status == VioStatus::ImuOnly && output.accepted && output.state);
    CHECK(!output.keyframe_selected && estimator.reference_features()->frame_id == 1);
    auto third = frame(3);
    auto invalid_depth = third;
    invalid_depth.depth_meters = cv::Mat(480, 640, CV_32FC1, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    output = estimator.process(invalid_depth, vision(invalid_depth, estimator.reference_features()));
    CHECK(output.status == VioStatus::ImuOnly && output.accepted);
    CHECK(estimator.window().frames.size() == 1);
    const auto fourth = frame(4);
    output = estimator.process(fourth, vision(fourth, estimator.reference_features()));
    CHECK(output.status == VioStatus::Tracking && output.accepted);
    auto fifth = frame(5);
    fifth.imu_frame_id = "other_imu";
    output = estimator.process(fifth, vision(fifth, estimator.reference_features()));
    CHECK(output.status == VioStatus::InvalidInput && !output.accepted);
    CHECK(estimator.latest_state()->frame_id == 4);
    fifth = frame(5);
    fifth.calibration.baseline_m *= 2;
    output = estimator.process(fifth, vision(fifth, estimator.reference_features()));
    CHECK(output.status == VioStatus::InvalidInput && !output.accepted);
    estimator.reset();
    CHECK(!estimator.latest_state() && estimator.window().frames.empty() && !estimator.reference_features());
}

void rejected_inertial_jump() {
    auto config = configuration();
    config.max_speed_mps = 2.;
    VioEstimator estimator(config);
    initialize(estimator);
    auto data = frame(2);
    for (auto& imu : data.imu)
        if (imu.timestamp_ns > kStart) imu.acceleration_mps2[0] += 50.;
    auto visual = vision(data, estimator.reference_features());
    visual.status = VisualStatus::GeometryRejected;
    visual.geometry.reset();
    const auto result = estimator.process(data, visual);
    CHECK(result.accepted && result.status == VioStatus::ImuOnly);
    CHECK(!result.publishable && !result.keyframe_selected);
    CHECK(estimator.latest_state()->frame_id == 2);
    CHECK(estimator.reference_features()->frame_id == 1);
}

void lost_reference() {
    VioEstimator estimator(configuration());
    initialize(estimator);
    for (int id : {2, 3}) {
        auto data = frame(id);
        auto visual = vision(data, estimator.reference_features());
        visual.status = VisualStatus::GeometryRejected;
        visual.geometry.reset();
        const auto result = estimator.process(data, visual);
        CHECK(result.accepted && result.status == VioStatus::ImuOnly && !result.keyframe_selected);
    }
    CHECK(estimator.reference_features()->frame_id == 3);
    auto data = frame(4);
    const auto recovered = estimator.process(data, vision(data, estimator.reference_features()));
    CHECK(recovered.accepted && recovered.status == VioStatus::Tracking);
}

void overlapping_imu_immutability() {
    VioEstimator estimator(configuration());
    initialize(estimator);
    auto second = frame(2);
    second.imu.front().angular_velocity_radps[0] += 0.01;
    const auto rejected = estimator.process(second, vision(second, estimator.reference_features()));
    CHECK(!rejected.accepted && rejected.status == VioStatus::InvalidInput);
    CHECK(estimator.latest_state()->frame_id == 1);
    second = frame(2);
    CHECK(estimator.process(second, vision(second, estimator.reference_features())).status == VioStatus::Tracking);
    bool threw = false;
    try { VioEstimator no_calibration(VioConfig{}); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

void rotating_rig_with_camera_extrinsic() {
    auto config = configuration();
    config.keyframe.rotation_threshold_deg = 1.5;
    config.keyframe.max_interval_ns = 3'000'000'000;
    cv::Matx33d camera_rotation;
    cv::Rodrigues(cv::Vec3d(0, 0.05, 0.1), camera_rotation);
    auto extrinsic = cv::Matx44d::eye();
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) extrinsic(r, c) = camera_rotation(r, c);
    extrinsic(0, 3) = 0.1;
    extrinsic(1, 3) = 0.02;
    extrinsic(2, 3) = 0.03;
    config.T_imu_camera = extrinsic;
    VioEstimator estimator(config);
    initialize(estimator);
    const auto first = frame(1);
    const auto first_visual = vision(first, nullptr);
    std::vector<cv::Vec4d> world_points;
    for (const auto& p : first_visual.current_features->keypoints) {
        const float depth = first.depth_meters.at<float>(static_cast<int>(p.y), static_cast<int>(p.x));
        world_points.push_back(extrinsic * cv::Vec4d((p.x - 320) * depth / 320,
                                                    (p.y - 240) * depth / 320, depth, 1));
    }
    const auto truth = [](std::uint64_t id) {
        const double angle = static_cast<double>(id - 1) * 0.01;
        auto pose = cv::Matx44d::eye();
        pose(0, 0) = pose(1, 1) = std::cos(angle);
        pose(1, 0) = std::sin(angle);
        pose(0, 1) = -std::sin(angle);
        return pose;
    };
    for (std::uint64_t id = 2; id <= 7; ++id) {
        auto data = frame(id);
        for (auto& imu : data.imu) if (imu.timestamp_ns > kStart) imu.angular_velocity_radps[2] += 0.1;
        auto visual = vision(data, estimator.reference_features());
        data.depth_meters.setTo(std::numeric_limits<float>::quiet_NaN());
        data.depth_valid_mask.setTo(0);
        const auto T_world_camera = truth(id) * extrinsic;
        const auto T_camera_world = T_world_camera.inv();
        for (std::size_t i = 0; i < world_points.size(); ++i) {
            const auto point = T_camera_world * world_points[i];
            const cv::Point2f pixel(static_cast<float>(320 * point[0] / point[2] + 320),
                                    static_cast<float>(320 * point[1] / point[2] + 240));
            visual.current_features->keypoints[i] = pixel;
            const int x = static_cast<int>(pixel.x), y = static_cast<int>(pixel.y);
            CHECK(x >= 0 && x < 640 && y >= 0 && y < 480);
            data.depth_meters.at<float>(y, x) = static_cast<float>(point[2]);
            data.depth_valid_mask.at<std::uint8_t>(y, x) = 255;
        }
        const auto T_world_reference = truth(*visual.reference_frame_id) * extrinsic;
        visual.geometry->T_reference_current = T_world_reference.inv() * T_world_camera;
        const auto output = estimator.process(data, visual);
        if (output.status != VioStatus::Tracking) throw std::runtime_error("rotating rig: " + output.detail);
        CHECK(output.accepted && output.state && output.T_world_camera);
        CHECK(cv::norm(cv::Mat(output.state->T_world_imu - truth(id))) < 1e-3);
        CHECK(cv::norm(cv::Mat(*output.T_world_camera - T_world_camera)) < 1e-3);
        CHECK(cv::norm(output.state->velocity_world_mps) < 1e-3);
        CHECK(output.keyframe_selected == (id == 4 || id == 7));
    }
}

}  // namespace

int main() {
    try {
        initializer_rules();
        tilted_initialization();
        camera_initialization();
        initialization_requires_visual_data();
        window_and_nonkeyframe_intervals();
        rejection_and_visual_recovery();
        lost_reference();
        rejected_inertial_jump();
        overlapping_imu_immutability();
        rotating_rig_with_camera_extrinsic();
        std::cout << "7 VIO estimator/initializer test groups passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "VIO estimator test failed: " << error.what() << '\n';
        return 1;
    }
}
