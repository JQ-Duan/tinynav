#include "frontend/vio/sliding_window.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace tinynav::frontend {
namespace {

void validate_pose(const cv::Matx44d& pose) {
    for (const double value : pose.val) {
        if (!std::isfinite(value)) throw std::invalid_argument("Window pose is not finite");
    }
    for (int col = 0; col < 4; ++col) {
        if (std::abs(pose(3, col) - (col == 3 ? 1.0 : 0.0)) > 1e-8) {
            throw std::invalid_argument("Window pose must be a homogeneous transform");
        }
    }
    const cv::Matx33d rotation(pose(0, 0), pose(0, 1), pose(0, 2),
                               pose(1, 0), pose(1, 1), pose(1, 2),
                               pose(2, 0), pose(2, 1), pose(2, 2));
    if (cv::norm(rotation.t() * rotation - cv::Matx33d::eye()) > 1e-6 ||
        std::abs(cv::determinant(rotation) - 1.0) > 1e-6) {
        throw std::invalid_argument("Window pose rotation is not a proper rotation");
    }
}

void validate_frame(const WindowFrame& frame) {
    validate_features(frame.features);
    validate_pose(frame.state.T_world_imu);
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(frame.state.velocity_world_mps[axis]) ||
            !std::isfinite(frame.state.bias.accelerometer_mps2[axis]) ||
            !std::isfinite(frame.state.bias.gyroscope_radps[axis])) {
            throw std::invalid_argument("Window state contains a non-finite velocity or bias");
        }
    }
    if (frame.state.frame_id != frame.features.frame_id ||
        frame.state.timestamp_ns != frame.features.timestamp_ns ||
        frame.depth_meters.dims != 2 || frame.depth_meters.type() != CV_32FC1 ||
        frame.depth_valid_mask.dims != 2 || frame.depth_valid_mask.type() != CV_8UC1 ||
        frame.depth_meters.size() != frame.features.image_size ||
        frame.depth_valid_mask.size() != frame.features.image_size ||
        frame.calibration.width != static_cast<std::uint32_t>(frame.features.image_size.width) ||
        frame.calibration.height != static_cast<std::uint32_t>(frame.features.image_size.height) ||
        !std::isfinite(frame.calibration.baseline_m) || frame.calibration.baseline_m <= 0) {
        throw std::invalid_argument("Window frame metadata, depth, and calibration do not agree");
    }
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(frame.calibration.left_intrinsics.val[i]) ||
            std::abs(frame.calibration.left_intrinsics.val[i] - frame.features.intrinsics.val[i]) > 1e-8) {
            throw std::invalid_argument("Window feature and depth intrinsics do not agree");
        }
    }
}

void validate_samples(const std::vector<PreparedImuSample>& samples,
                      TimestampNs start, TimestampNs end) {
    if (samples.size() < 2 || samples.front().timestamp_ns > start ||
        samples.back().timestamp_ns < end) {
        throw std::invalid_argument("Window IMU edge lacks complete interval coverage");
    }
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (i != 0 && samples[i].timestamp_ns <= samples[i - 1].timestamp_ns) {
            throw std::invalid_argument("Window IMU samples must have strictly increasing timestamps");
        }
        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(samples[i].acceleration_mps2[axis]) ||
                !std::isfinite(samples[i].angular_velocity_radps[axis])) {
                throw std::invalid_argument("Window IMU samples must be finite");
            }
        }
    }
}

void validate_window(const WindowData& window, std::size_t capacity) {
    if (window.frames.size() > capacity ||
        window.imu_edges.size() != (window.frames.empty() ? 0 : window.frames.size() - 1)) {
        throw std::invalid_argument("Window capacity or IMU edge count is invalid");
    }
    std::map<std::uint64_t, std::size_t> indices;
    for (std::size_t i = 0; i < window.frames.size(); ++i) {
        const auto& frame = window.frames[i];
        validate_frame(frame);
        if (!indices.emplace(frame.state.frame_id, i).second ||
            (i != 0 && frame.state.timestamp_ns <= window.frames[i - 1].state.timestamp_ns)) {
            throw std::invalid_argument("Window frames must have unique IDs and increasing timestamps");
        }
        if (i == 0) continue;
        const auto& previous = window.frames[i - 1];
        const auto& edge = window.imu_edges[i - 1];
        if (edge.from_frame_id != previous.state.frame_id || edge.to_frame_id != frame.state.frame_id) {
            throw std::invalid_argument("Window IMU edges must connect adjacent frames in order");
        }
        validate_samples(edge.samples, previous.state.timestamp_ns, frame.state.timestamp_ns);
    }
    for (const auto& link : window.visual_links) {
        const auto reference = indices.find(link.reference_frame_id);
        const auto current = indices.find(link.current_frame_id);
        if (reference == indices.end() || current == indices.end() || reference->second >= current->second) {
            throw std::invalid_argument("Window visual link must connect an earlier retained frame");
        }
        const auto& reference_features = window.frames[reference->second].features;
        const auto& current_features = window.frames[current->second].features;
        for (const auto& match : link.inlier_matches) {
            if (match.reference_index >= reference_features.keypoints.size() ||
                match.current_index >= current_features.keypoints.size() ||
                !std::isfinite(match.score)) {
                throw std::invalid_argument("Window visual link has an invalid match");
            }
        }
    }
}

WindowData clone_window(const WindowData& window) {
    WindowData clone = window;
    for (auto& frame : clone.frames) {
        frame.features.descriptors = frame.features.descriptors.clone();
        frame.depth_meters = frame.depth_meters.clone();
        frame.depth_valid_mask = frame.depth_valid_mask.clone();
    }
    return clone;
}

}  // namespace

SlidingWindow::SlidingWindow(std::size_t capacity) : capacity_(capacity) {
    if (capacity_ < 2) throw std::invalid_argument("A VIO window needs capacity for at least two frames");
}

SlidingWindow::~SlidingWindow() = default;

WindowData SlidingWindow::propose(const WindowFrame& current,
                                  const std::vector<PreparedImuSample>& interval_samples,
                                  const std::optional<VisualLink>& link) const {
    validate_frame(current);
    WindowData candidate = data_;
    if (candidate.frames.empty()) {
        if (!interval_samples.empty() || link) {
            throw std::invalid_argument("Initial window frame has no preceding IMU edge or visual link");
        }
    } else {
        const auto& previous = candidate.frames.back();
        if (current.state.timestamp_ns <= previous.state.timestamp_ns ||
            std::any_of(candidate.frames.begin(), candidate.frames.end(), [&](const auto& frame) {
                return frame.state.frame_id == current.state.frame_id;
            })) {
            throw std::invalid_argument("Candidate must be a distinct later frame");
        }
        validate_samples(interval_samples, previous.state.timestamp_ns, current.state.timestamp_ns);
        if (link && (link->reference_frame_id != previous.state.frame_id ||
                     link->current_frame_id != current.state.frame_id)) {
            throw std::invalid_argument("Candidate visual link must reference the latest retained keyframe");
        }
        candidate.imu_edges.push_back({previous.state.frame_id, current.state.frame_id, interval_samples});
        if (link) candidate.visual_links.push_back(*link);
    }
    candidate.frames.push_back(current);
    if (candidate.frames.size() > capacity_) {
        const auto removed_id = candidate.frames.front().state.frame_id;
        candidate.frames.erase(candidate.frames.begin());
        candidate.imu_edges.erase(candidate.imu_edges.begin());
        candidate.visual_links.erase(std::remove_if(candidate.visual_links.begin(), candidate.visual_links.end(),
            [&](const auto& edge) { return edge.reference_frame_id == removed_id || edge.current_frame_id == removed_id; }),
            candidate.visual_links.end());
    }
    validate_window(candidate, capacity_);
    return clone_window(candidate);
}

void SlidingWindow::commit(const WindowData& window) {
    validate_window(window, capacity_);
    auto owned = clone_window(window);
    data_ = std::move(owned);
}

const WindowData& SlidingWindow::data() const { return data_; }

const WindowFrame* SlidingWindow::latest() const {
    return data_.frames.empty() ? nullptr : &data_.frames.back();
}

void SlidingWindow::reset() { data_ = WindowData{}; }

}  // namespace tinynav::frontend
