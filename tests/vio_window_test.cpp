#include "frontend/vio/keyframe_selector.hpp"
#include "frontend/vio/sliding_window.hpp"
#include "frontend/vio/track_manager.hpp"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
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

void invalid_argument(const std::function<void()>& action) {
    bool rejected = false;
    try { action(); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
}

WindowFrame frame(std::uint64_t id, TimestampNs timestamp, std::size_t count = 6) {
    WindowFrame result;
    result.state.frame_id = result.features.frame_id = id;
    result.state.timestamp_ns = result.features.timestamp_ns = timestamp;
    result.features.image_size = cv::Size(16, 16);
    result.features.intrinsics = cv::Matx33d(20, 0, 8, 0, 20, 8, 0, 0, 1);
    result.features.valid.assign(count, 1);
    for (std::size_t i = 0; i < count; ++i) {
        result.features.keypoints.emplace_back(static_cast<float>(i % 12 + 1),
                                               static_cast<float>(i % 10 + 1));
    }
    result.features.descriptors = cv::Mat(static_cast<int>(count), 2, CV_32F, cv::Scalar(0.5));
    result.depth_meters = cv::Mat(16, 16, CV_32F, cv::Scalar(2));
    result.depth_valid_mask = cv::Mat(16, 16, CV_8U, cv::Scalar(255));
    result.calibration.width = result.calibration.height = 16;
    result.calibration.left_intrinsics = result.calibration.right_intrinsics = result.features.intrinsics;
    result.calibration.baseline_m = 0.1;
    return result;
}

std::vector<PreparedImuSample> samples(TimestampNs start, TimestampNs end) {
    std::vector<PreparedImuSample> result;
    for (const auto time : {start, start + (end - start) / 2, end}) {
        PreparedImuSample sample;
        sample.timestamp_ns = time;
        sample.acceleration_mps2 = {0, 0, 9.81};
        result.push_back(sample);
    }
    return result;
}

VisualLink link(std::uint64_t reference, std::uint64_t current) {
    return {reference, current, {{0, 0, 0.9F}}};
}

void window_ownership_and_pruning() {
    SlidingWindow window(2);
    auto first = frame(50, 100);
    auto initial = window.propose(first, {});
    CHECK(window.latest() == nullptr);
    first.depth_meters.setTo(7);
    CHECK(initial.frames[0].depth_meters.at<float>(1, 1) == 2);
    window.commit(initial);
    initial.frames[0].depth_meters.setTo(8);
    CHECK(window.latest()->depth_meters.at<float>(1, 1) == 2);

    auto second = window.propose(frame(7, 200), samples(100, 200), link(50, 7));
    CHECK(window.latest()->state.frame_id == 50);
    second.frames[0].features.descriptors.setTo(3);
    CHECK(window.latest()->features.descriptors.at<float>(0, 0) == 0.5F);
    window.commit(second);
    second.frames.back().depth_meters.setTo(9);
    CHECK(window.latest()->depth_meters.at<float>(1, 1) == 2);

    auto third = window.propose(frame(900, 300), samples(200, 300), link(7, 900));
    CHECK(window.latest()->state.frame_id == 7);
    CHECK(window.data().frames.front().state.frame_id == 50);
    CHECK(third.frames.size() == 2);
    CHECK(third.frames.front().state.frame_id == 7);
    CHECK(third.imu_edges.size() == 1);
    CHECK(third.imu_edges[0].from_frame_id == 7 && third.imu_edges[0].to_frame_id == 900);
    CHECK(third.visual_links.size() == 1 && third.visual_links[0].reference_frame_id == 7);
    window.commit(third);
    CHECK(window.latest()->state.frame_id == 900);
    window.reset();
    CHECK(window.latest() == nullptr && window.data().frames.empty());
}

void window_rejects_broken_state_and_intervals() {
    invalid_argument([] { SlidingWindow bad(1); });
    SlidingWindow window;
    const auto first = frame(1, 100);
    invalid_argument([&] { window.propose(first, samples(0, 100)); });
    window.commit(window.propose(first, {}));
    invalid_argument([&] { window.propose(frame(2, 200), samples(101, 200)); });
    invalid_argument([&] { window.propose(frame(2, 200), samples(100, 199)); });
    auto unordered = samples(100, 200);
    unordered[1].timestamp_ns = 100;
    invalid_argument([&] { window.propose(frame(2, 200), unordered); });
    auto nonfinite = samples(100, 200);
    nonfinite[1].angular_velocity_radps[0] = std::numeric_limits<double>::quiet_NaN();
    invalid_argument([&] { window.propose(frame(2, 200), nonfinite); });
    invalid_argument([&] { window.propose(frame(1, 200), samples(100, 200)); });
    invalid_argument([&] { window.propose(frame(2, 90), samples(90, 100)); });
    invalid_argument([&] { window.propose(frame(2, 200), samples(100, 200), link(0, 2)); });
    auto bad_frame = frame(2, 200);
    bad_frame.state.T_world_imu(0, 0) = 0.5;
    invalid_argument([&] { window.propose(bad_frame, samples(100, 200)); });
    auto candidate = window.propose(frame(2, 200), samples(100, 200), link(1, 2));
    candidate.imu_edges[0].from_frame_id = 99;
    invalid_argument([&] { window.commit(candidate); });
    CHECK(window.latest()->state.frame_id == 1);
    candidate = window.propose(frame(2, 200), samples(100, 200), link(1, 2));
    candidate.visual_links[0].inlier_matches[0].current_index = 100;
    invalid_argument([&] { window.commit(candidate); });
    CHECK(window.latest()->state.frame_id == 1);
}

void tracks_keep_original_indices() {
    WindowData data;
    data.frames = {frame(50, 100, 1505), frame(7, 200, 3), frame(900, 300, 6)};
    data.visual_links = {
        {50, 7, {{1502, 2, 0.9F}, {0, 0, 0.9F}}},
        {7, 900, {{2, 4, 0.9F}, {0, 0, 0.9F}}}};
    TrackManager manager;
    const auto result = manager.build(data);
    CHECK(result.status == TrackBuildStatus::Ready);
    CHECK(result.tracks.size() == 2 && result.rejected_matches == 0);
    const auto& track = result.tracks[1].observations;
    CHECK(track.size() == 3);
    CHECK(track[0].frame_id == 50 && track[0].feature_index == 1502);
    CHECK(track[1].frame_id == 7 && track[1].feature_index == 2);
    CHECK(track[2].frame_id == 900 && track[2].feature_index == 4);
    CHECK(track[2].depth_m == 2.0);
    CHECK(track[2].pixel == data.frames[2].features.keypoints[4]);
    std::reverse(data.visual_links.begin(), data.visual_links.end());
    const auto reordered = manager.build(data);
    CHECK(reordered.status == TrackBuildStatus::Ready && reordered.tracks.size() == 2);
    CHECK(reordered.tracks[1].observations[0].feature_index == 1502);
}

void tracks_reject_conflicts_and_bad_observations() {
    WindowData data;
    data.frames = {frame(1, 100), frame(2, 200), frame(3, 300)};
    data.visual_links = {
        {1, 2, {{0, 0, 0.9F}, {0, 0, 0.9F}}},
        {2, 3, {{0, 0, 0.8F}}},
        {1, 3, {{1, 0, 0.7F}}}};
    TrackManager manager;
    auto result = manager.build(data);
    CHECK(result.status == TrackBuildStatus::Ready);
    CHECK(result.tracks.size() == 1 && result.tracks[0].observations.size() == 3);
    CHECK(result.rejected_matches == 1);
    CHECK(result.tracks[0].observations[0].feature_index == 0);

    data.frames[1].features.valid[0] = 0;
    result = manager.build(data);
    CHECK(result.status == TrackBuildStatus::Ready);
    CHECK(result.rejected_matches == 3);
    CHECK(result.tracks.size() == 1 && result.tracks[0].observations.size() == 2);
    data.frames[2].depth_meters.at<float>(1, 1) = std::numeric_limits<float>::quiet_NaN();
    result = manager.build(data);
    CHECK(result.status == TrackBuildStatus::Ready && result.tracks.empty());

    data.visual_links.back().inlier_matches[0].reference_index = 100;
    result = manager.build(data);
    CHECK(result.status == TrackBuildStatus::InvalidInput && result.tracks.empty());
    data.visual_links.back().inlier_matches[0].reference_index = 1;
    data.visual_links.back().current_frame_id = 999;
    CHECK(manager.build(data).status == TrackBuildStatus::InvalidInput);
    CHECK(manager.build(WindowData{}).status == TrackBuildStatus::Ready);
}

cv::Matx44d rotated(double degrees) {
    cv::Matx33d rotation;
    cv::Rodrigues(cv::Vec3d(0, 0, degrees * std::acos(-1.0) / 180.0), rotation);
    cv::Matx44d pose = cv::Matx44d::eye();
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) pose(row, col) = rotation(row, col);
    }
    return pose;
}

void keyframe_thresholds_and_camera_lever_arm() {
    NavState reference;
    reference.frame_id = 1;
    NavState current;
    current.frame_id = 2;
    current.timestamp_ns = 1'000'000'000;
    KeyframeSelector selector;
    CHECK(!selector.should_select(reference, current));
    current.T_world_imu(0, 3) = 0.1;
    CHECK(!selector.should_select(reference, current));
    current.T_world_imu(0, 3) = 0.101;
    CHECK(selector.should_select(reference, current));
    current.T_world_imu = rotated(0.2);
    CHECK(selector.should_select(reference, current));
    current.T_world_imu = cv::Matx44d::eye();
    current.timestamp_ns = 3'000'000'000;
    CHECK(!selector.should_select(reference, current));
    ++current.timestamp_ns;
    CHECK(selector.should_select(reference, current));

    KeyframeConfig config;
    config.translation_threshold_m = 1.0;
    config.rotation_threshold_deg = 180;
    current.timestamp_ns = 1'000'000'000;
    current.T_world_imu = rotated(90);
    cv::Matx44d extrinsic = cv::Matx44d::eye();
    extrinsic(0, 3) = 1;
    CHECK(!KeyframeSelector(config).should_select(reference, current));
    CHECK(KeyframeSelector(config, extrinsic).should_select(reference, current));
    current.T_world_imu(0, 0) = 0.5;
    invalid_argument([&] { selector.should_select(reference, current); });
    current.T_world_imu = cv::Matx44d::eye();
    current.timestamp_ns = reference.timestamp_ns;
    invalid_argument([&] { selector.should_select(reference, current); });
    config.rotation_threshold_deg = 181;
    invalid_argument([&] { KeyframeSelector bad(config); });
}

}  // namespace

int main() {
    try {
        window_ownership_and_pruning();
        window_rejects_broken_state_and_intervals();
        tracks_keep_original_indices();
        tracks_reject_conflicts_and_bad_observations();
        keyframe_thresholds_and_camera_lever_arm();
        std::cout << "5 VIO window/track/keyframe test groups passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "VIO window tests failed: " << error.what() << '\n';
        return 1;
    }
}
