#include "frontend/vio/vio_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace tinynav::frontend {
namespace {

cv::Matx44d require_extrinsic(const VioConfig& config) {
    if (!config.T_imu_camera) throw std::invalid_argument("VIO requires an explicit T_imu_camera calibration");
    return *config.T_imu_camera;
}

bool rigid_pose(const cv::Matx44d& pose) {
    if (!cv::checkRange(cv::Mat(pose))) return false;
    const cv::Matx33d rotation(pose(0, 0), pose(0, 1), pose(0, 2),
                              pose(1, 0), pose(1, 1), pose(1, 2),
                              pose(2, 0), pose(2, 1), pose(2, 2));
    return cv::norm(cv::Mat(rotation.t() * rotation - cv::Matx33d::eye())) < 1e-6 &&
           std::abs(cv::determinant(rotation) - 1.0) < 1e-6 &&
           std::abs(pose(3, 0)) < 1e-9 && std::abs(pose(3, 1)) < 1e-9 &&
           std::abs(pose(3, 2)) < 1e-9 && std::abs(pose(3, 3) - 1) < 1e-9;
}

bool same_calibration(const StereoCalibration& a, const StereoCalibration& b) {
    return a.width == b.width && a.height == b.height &&
           a.left_frame_id == b.left_frame_id && a.right_frame_id == b.right_frame_id &&
           std::abs(a.baseline_m - b.baseline_m) < 1e-9 &&
           cv::norm(cv::Mat(a.left_intrinsics - b.left_intrinsics)) < 1e-9 &&
           cv::norm(cv::Mat(a.right_intrinsics - b.right_intrinsics)) < 1e-9;
}

void validate_frame_input(const PreparedFrame& frame, const VisualResult& visual) {
    if (frame.left_gray.empty() || frame.left_gray.type() != CV_8UC1 || frame.left_gray.dims != 2 ||
        frame.depth_meters.type() != CV_32FC1 || frame.depth_meters.dims != 2 ||
        frame.depth_meters.size() != frame.left_gray.size() ||
        frame.depth_valid_mask.type() != CV_8UC1 || frame.depth_valid_mask.dims != 2 ||
        frame.depth_valid_mask.size() != frame.left_gray.size() ||
        frame.calibration.width != static_cast<std::uint32_t>(frame.left_gray.cols) ||
        frame.calibration.height != static_cast<std::uint32_t>(frame.left_gray.rows) ||
        !std::isfinite(frame.calibration.baseline_m) || frame.calibration.baseline_m <= 0 ||
        frame.imu_end_ns != frame.timestamp_ns || frame.imu_start_ns > frame.imu_end_ns ||
        frame.imu_frame_id.empty()) {
        throw std::invalid_argument("Invalid PreparedFrame layout, calibration, time interval, or IMU frame ID");
    }
    if (visual.status == VisualStatus::InvalidInput) throw std::invalid_argument("Visual frontend rejected its input: " + visual.detail);
    if (visual.current_features) {
        const auto& features = *visual.current_features;
        validate_features(features);
        if (features.frame_id != frame.id || features.timestamp_ns != frame.timestamp_ns ||
            features.image_size != frame.left_gray.size() ||
            cv::norm(cv::Mat(features.intrinsics - frame.calibration.left_intrinsics)) > 1e-9) {
            throw std::invalid_argument("Visual features do not belong to this prepared frame/calibration");
        }
    }
    if (visual.status == VisualStatus::Ready &&
        (!visual.current_features || !visual.geometry || visual.geometry->status != GeometryStatus::Ready ||
         !visual.geometry->T_reference_current || !rigid_pose(*visual.geometry->T_reference_current) ||
         visual.geometry->inlier_matches.size() < 6 || !visual.reference_frame_id)) {
        throw std::invalid_argument("Ready visual result has no usable geometry");
    }
}

std::vector<PreparedImuSample> merge_samples(const std::vector<PreparedImuSample>& first,
                                            const std::vector<PreparedImuSample>& second) {
    std::vector<PreparedImuSample> combined;
    combined.reserve(first.size() + second.size());
    auto a = first.begin();
    auto b = second.begin();
    while (a != first.end() || b != second.end()) {
        if (b == second.end() || (a != first.end() && a->timestamp_ns < b->timestamp_ns)) {
            combined.push_back(*a++);
        } else if (a == first.end() || b->timestamp_ns < a->timestamp_ns) {
            combined.push_back(*b++);
        } else {
            if (a->acceleration_mps2 != b->acceleration_mps2 || a->angular_velocity_radps != b->angular_velocity_radps) {
                throw std::invalid_argument("An IMU sample changed between overlapping frame intervals");
            }
            combined.push_back(*a++);
            ++b;
        }
    }
    return combined;
}

std::vector<PreparedImuSample> after_anchor(const std::vector<PreparedImuSample>& samples, TimestampNs anchor) {
    auto begin = std::upper_bound(samples.begin(), samples.end(), anchor,
        [](TimestampNs time, const auto& sample) { return time < sample.timestamp_ns; });
    if (begin != samples.begin()) --begin;
    return {begin, samples.end()};
}

WindowFrame make_frame(const PreparedFrame& frame, const FeatureSet& features, const NavState& state) {
    return {state, features, frame.calibration, frame.depth_meters, frame.depth_valid_mask};
}

std::size_t usable_feature_count(const PreparedFrame& frame, const FeatureSet& features) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < features.keypoints.size(); ++i) {
        if (!features.valid[i]) continue;
        const auto& point = features.keypoints[i];
        const int x = static_cast<int>(point.x);
        const int y = static_cast<int>(point.y);
        const float depth = frame.depth_meters.at<float>(y, x);
        if (frame.depth_valid_mask.at<std::uint8_t>(y, x) && std::isfinite(depth) && depth > 0.1F && depth < 10.0F) ++count;
    }
    return count;
}

}  // namespace

VioEstimator::VioEstimator(VioConfig config)
    : config_(std::move(config)), initializer_(config_.initializer, config_.gravity_mps2),
      preintegrator_(config_.imu_noise, config_.gravity_mps2, config_.max_imu_gap_ns),
      window_(config_.window_capacity), optimizer_(config_),
      keyframes_(config_.keyframe, require_extrinsic(config_)) {
    if (config_.max_speed_mps && (!std::isfinite(*config_.max_speed_mps) || *config_.max_speed_mps <= 0))
        throw std::invalid_argument("Invalid translation speed limit");
    if (config_.max_pending_imu_samples < 2) throw std::invalid_argument("IMU history capacity must retain interval brackets");
}

VioEstimator::~VioEstimator() = default;

InitializationSampleStatus VioEstimator::add_imu(const PreparedImuSample& sample) { return initializer_.add(sample); }

VioResult VioEstimator::process(const PreparedFrame& frame, const VisualResult& visual) {
    VioResult result;
    try {
        validate_frame_input(frame, visual);
        if ((!config_.imu_frame_id.empty() && frame.imu_frame_id != config_.imu_frame_id) ||
            (!imu_frame_id_.empty() && frame.imu_frame_id != imu_frame_id_)) {
            throw std::invalid_argument("IMU coordinate frame changed or does not match calibration");
        }
        if (!latest_state_) {
            if (visual.reference_frame_id) throw std::invalid_argument("VIO initialization cannot use an external/stale reference");
            if (!visual.current_features || usable_feature_count(frame, *visual.current_features) < config_.optimizer.min_tracks) {
                result.status = VioStatus::WaitingForInitialization;
                result.detail = "Waiting for enough valid initial features with depth";
                return result;
            }
            const auto coverage = preintegrator_.integrate(frame.imu, frame.timestamp_ns, frame.timestamp_ns, config_.initializer.initial_bias);
            if (coverage.status != ImuIntegrationStatus::Ready) {
                result.status = VioStatus::ImuUnavailable;
                result.detail = coverage.detail;
                return result;
            }
            // Supplemental feed only; add_imu() supplies the complete startup
            // stream. Ignore already-fed boundary samples here.
            for (const auto& sample : frame.imu) initializer_.add(sample);
            auto initialized = initializer_.initialize(frame.timestamp_ns);
            if (initialized.status != InitializationStatus::Ready) {
                result.status = VioStatus::WaitingForInitialization;
                result.detail = initialized.detail;
                return result;
            }
            auto state = *initialized.state;
            state.frame_id = frame.id;
            if (cv::norm(state.bias.accelerometer_mps2) > config_.optimizer.max_accel_bias_mps2 ||
                cv::norm(state.bias.gyroscope_radps) > config_.optimizer.max_gyro_bias_radps) {
                throw std::invalid_argument("Initialized bias exceeds configured bounds");
            }
            auto candidate = window_.propose(make_frame(frame, *visual.current_features, state), {});
            auto pending = after_anchor(frame.imu, frame.timestamp_ns);
            auto imu_frame = frame.imu_frame_id;
            if (pending.size() > config_.max_pending_imu_samples) throw std::invalid_argument("Initial IMU history exceeds capacity");
            window_.commit(candidate);
            latest_state_ = state;
            last_visual_ = state;
            pending_imu_ = std::move(pending);
            imu_frame_id_ = std::move(imu_frame);
            result.status = VioStatus::Initialized;
            result.accepted = result.keyframe_selected = true;
            result.state = state;
            result.T_world_camera = state.T_world_imu * *config_.T_imu_camera;
            return result;
        }
        if (frame.timestamp_ns <= latest_state_->timestamp_ns || frame.id <= latest_state_->frame_id ||
            frame.imu_start_ns != latest_state_->timestamp_ns || frame.first_frame) {
            throw std::invalid_argument("Frame ordering/IMU start does not match the last consumed VIO state; reset the pipeline on restart");
        }
        const auto* reference = window_.latest();
        if (!reference || !same_calibration(frame.calibration, reference->calibration)) {
            throw std::invalid_argument("Camera calibration changed within the VIO session");
        }
        if (!visual.reference_frame_id || *visual.reference_frame_id != reference->state.frame_id ||
            visual.status == VisualStatus::FeaturesOnly) {
            throw std::invalid_argument("Visual result must use VIO's current retained reference keyframe");
        }
        const auto step = preintegrator_.integrate(frame.imu, latest_state_->timestamp_ns, frame.timestamp_ns, latest_state_->bias);
        if (step.status != ImuIntegrationStatus::Ready) {
            result.status = VioStatus::ImuUnavailable;
            result.detail = step.detail;
            return result;
        }
        auto pending = merge_samples(pending_imu_, frame.imu);
        if (pending.size() > config_.max_pending_imu_samples) {
            result.status = VioStatus::ImuUnavailable;
            result.detail = "IMU history capacity exceeded without a new keyframe; reset is required";
            return result;
        }
        // Predict from the retained keyframe, integrating the complete raw span
        // with its latest optimized bias. This avoids accumulating predictions
        // based on historical bias estimates after non-keyframe optimization.
        const auto full = preintegrator_.integrate(pending, reference->state.timestamp_ns, frame.timestamp_ns, reference->state.bias);
        if (full.status != ImuIntegrationStatus::Ready) {
            result.status = VioStatus::ImuUnavailable;
            result.detail = full.detail;
            return result;
        }
        auto predicted = preintegrator_.predict(reference->state, full);
        predicted.frame_id = frame.id;
        result.status = VioStatus::ImuOnly;
        result.detail = visual.detail.empty() ? "No accepted visual constraint; using IMU prediction" : visual.detail;
        auto output_state = predicted;
        const auto plausible = [&](const NavState& s, const NavState& previous) {
            if (!config_.max_speed_mps) return true;
            const auto delta = s.T_world_imu.get_minor<3,1>(0,3) - previous.T_world_imu.get_minor<3,1>(0,3);
            const double dt = (s.timestamp_ns - previous.timestamp_ns) * 1e-9;
            return cv::norm(delta) <= dt * *config_.max_speed_mps &&
                cv::norm(s.velocity_world_mps) <= *config_.max_speed_mps;
        };
        if (visual.status == VisualStatus::Ready) {
            auto initial = predicted;
            const auto& extrinsic = *config_.T_imu_camera;
            initial.T_world_imu = reference->state.T_world_imu * extrinsic *
                                  *visual.geometry->T_reference_current * extrinsic.inv();
            const VisualLink link{reference->state.frame_id, frame.id, visual.geometry->inlier_matches};
            auto candidate = window_.propose(make_frame(frame, *visual.current_features, initial), pending, link);
            const auto tracked = tracks_.build(candidate);
            if (tracked.status != TrackBuildStatus::Ready) throw std::invalid_argument(tracked.detail);
            const auto optimized = optimizer_.optimize(candidate, tracked.tracks);
            result.optimization = optimized.statistics;
            if (optimized.status == OptimizationStatus::Ready && !plausible(optimized.states.back(),*last_visual_)) {
                result.detail = "Visual step exceeded speed limit; using IMU prediction";
            } else if (optimized.status == OptimizationStatus::Ready) {
                for (std::size_t i = 0; i < candidate.frames.size(); ++i) candidate.frames[i].state = optimized.states.at(i);
                output_state = candidate.frames.back().state;
                // Use the optimized reference state, not a stale pre-solve pose.
                const auto solved_reference = std::find_if(candidate.frames.begin(), candidate.frames.end(),
                    [&](const auto& item) { return item.state.frame_id == reference->state.frame_id; });
                if (solved_reference == candidate.frames.end()) throw std::runtime_error("Optimized window lost its reference keyframe");
                const bool keep = keyframes_.should_select(solved_reference->state, output_state);
                if (keep) {
                    pending = after_anchor(pending, frame.timestamp_ns);
                    window_.commit(candidate);
                } else {
                    // A rejected candidate does not evict an older retained
                    // keyframe. Update only the retained states that were solved.
                    auto retained = window_.data();
                    for (auto& old_frame : retained.frames) {
                        const auto updated = std::find_if(candidate.frames.begin(), candidate.frames.end(),
                            [&](const auto& item) { return item.state.frame_id == old_frame.state.frame_id; });
                        if (updated != candidate.frames.end()) old_frame.state = updated->state;
                    }
                    window_.commit(retained);
                }
                result.status = VioStatus::Tracking;
                result.keyframe_selected = keep;
                result.detail.clear();
            } else {
                result.detail = "Visual optimization unavailable; using IMU prediction: " + optimized.detail;
            }
        }
        // The SDK guard also bounds a single blind translation. A long gap
        // can yield a large displacement even at a moderate average speed.
        const auto imu_step = predicted.T_world_imu.get_minor<3,1>(0,3) -
                              latest_state_->T_world_imu.get_minor<3,1>(0,3);
        if (result.status == VioStatus::ImuOnly && (!plausible(output_state,*latest_state_) ||
            (config_.max_speed_mps && cv::norm(imu_step) > 0.5))) {
            result.publishable = false;
            result.detail = "IMU prediction exceeded speed or step limit";
        }
        // Do not keep matching an old view indefinitely after a fast turn.
        // Re-seed the visual window at the propagated state, preserving IMU
        // bias and time. This frame is still degraded and cannot enter a map.
        auto losses = result.status == VioStatus::ImuOnly ? consecutive_losses_ + 1 : 0;
        if (losses >= 2 && visual.current_features &&
            usable_feature_count(frame, *visual.current_features) >= config_.optimizer.min_tracks) {
            WindowData seed;
            seed.frames.push_back(make_frame(frame, *visual.current_features, predicted));
            pending = after_anchor(pending, frame.timestamp_ns);
            result.detail += "; re-seeded visual window from IMU";
            window_.commit(seed);
            losses = 0;
        }
        consecutive_losses_ = losses;
        pending_imu_ = std::move(pending);
        latest_state_ = output_state;
        if (result.status == VioStatus::Tracking) last_visual_ = output_state;
        result.accepted = true;
        result.state = output_state;
        result.T_world_camera = output_state.T_world_imu * *config_.T_imu_camera;
        return result;
    } catch (const std::invalid_argument& error) {
        result.status = VioStatus::InvalidInput;
        result.detail = error.what();
    } catch (const std::exception& error) {
        result.status = VioStatus::OptimizationFailed;
        result.detail = error.what();
    }
    return result;
}

const FeatureSet* VioEstimator::reference_features() const {
    const auto* frame = window_.latest();
    return frame ? &frame->features : nullptr;
}

const WindowData& VioEstimator::window() const { return window_.data(); }

std::optional<NavState> VioEstimator::latest_state() const { return latest_state_; }

void VioEstimator::reset() {
    initializer_.reset();
    window_.reset();
    latest_state_.reset();
    last_visual_.reset();
    pending_imu_.clear();
    imu_frame_id_.clear();
    consecutive_losses_ = 0;
}

}  // namespace tinynav::frontend
