#include "processing.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tinynav::zed {
namespace {

double rotation_delta(const Pose& a, const Pose& b) {
    double cosine = ((a.linear().transpose() * b.linear()).trace() - 1.) / 2.;
    return std::acos(std::clamp(cosine, -1., 1.));
}

Stamp median(const std::deque<Stamp>& offsets) {
    auto sorted = offsets;
    std::sort(sorted.begin(), sorted.end());
    return (sorted[sorted.size()/2] + sorted[(sorted.size()-1)/2]) / 2;
}

}  // namespace

void Options::validate() const {
    if (fps <= 0 || output_width < 0 || output_height < 0 ||
        (output_width == 0) != (output_height == 0) || !(max_depth > min_depth) ||
        min_pose_confidence < 0 || min_pose_confidence > 100 || tracking_recovery_frames < 1 ||
        !(max_camera_tilt_deg >= 0 && max_camera_tilt_deg <= 180)) {
        throw std::invalid_argument("invalid ZED dimensions, frame rate, depth or pose thresholds");
    }
    for (double limit : {min_depth, max_depth, max_tracking_step, max_tracking_speed,
                         max_tracking_angular_speed, keyframe_translation, keyframe_rotation_deg}) {
        if (!(limit > 0) || !std::isfinite(limit)) {
            throw std::invalid_argument("ZED range and motion limits must be finite and positive");
        }
    }
}

Stamp steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

Pose navigation_pose(const Pose& optical) {
    Pose image_to_nav = Pose::Identity();
    image_to_nav.linear() << 0., 0., 1., -1., 0., 0., 0., -1., 0.;
    // Preserve optical axes of the camera, rotate only the world frame.
    return image_to_nav * optical;
}

bool TrackingGuard::stable(const Pose& from, const Pose& to, Stamp dt) const {
    const double step = (to.translation() - from.translation()).norm();
    const double elapsed = std::max(1e-6, dt * 1e-9);
    return step <= limits_.max_tracking_step && step / elapsed <= limits_.max_tracking_speed &&
           rotation_delta(from, to) / elapsed <= limits_.max_tracking_angular_speed;
}

TrackingResult TrackingGuard::update(const Pose& raw, Stamp stamp, int confidence) {
    TrackingResult result;
    auto reject = [&](const char* reason) {
        result.rejection = reason;
        return result;
    };
    if (!raw.matrix().allFinite() || stamp <= raw_ns_) return reject("invalid_pose_or_time");
    const bool raw_stable = raw_ && stable(*raw_, raw, stamp - raw_ns_);
    raw_ = raw;
    raw_ns_ = stamp;
    const int required = limits_.tracking_recovery_frames;
    const bool confident = confidence >= limits_.min_pose_confidence;
    if (std::acos(std::clamp(-raw(2,1), -1., 1.)) > limits_.max_camera_tilt_deg * radians) {
        tilt_recovery_ = required;
        recovery_ = 0;
        return reject("camera_tilt");
    }
    if (tilt_recovery_) {
        tilt_recovery_ = raw_stable && confident ? tilt_recovery_ - 1 : required;
        if (tilt_recovery_) return reject("tilt_recovery");
    }
    if (!confident) {
        recovery_ = 0;
        return reject("low_confidence");
    }
    Pose candidate = alignment_ * raw;
    if (accepted_ && !stable(*accepted_, candidate, stamp - accepted_ns_)) {
        recovery_ = raw_stable ? recovery_ + 1 : 0;
        if (recovery_ < required) return reject("pose_discontinuity");
        // Recover yaw and translation only. Real roll and pitch follow gravity.
        Eigen::Matrix3d delta = accepted_->linear() * raw.linear().transpose();
        double yaw = std::atan2(delta(1,0) - delta(0,1), delta(0,0) + delta(1,1));
        alignment_.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        alignment_.translation() = accepted_->translation() - alignment_.linear() * raw.translation();
        candidate = alignment_ * raw;
    }
    recovery_ = 0;
    if (accepted_ && stamp - accepted_ns_ > 100000) {
        result.velocity = (candidate.translation() - accepted_->translation()) /
                          ((stamp - accepted_ns_) * 1e-9);
    }
    accepted_ = candidate;
    accepted_ns_ = stamp;
    result.accepted = candidate;
    if (!key_ || (candidate.translation() - key_->translation()).norm() >= limits_.keyframe_translation ||
        rotation_delta(*key_, candidate) >= limits_.keyframe_rotation_deg * radians ||
        stamp - key_ns_ >= 3000000000LL) {
        key_ = candidate;
        key_ns_ = stamp;
        result.keyframe = true;
    }
    return result;
}

SensorClock::SensorClock(Clock sdk, Clock ros, Clock steady)
    : sdk_(std::move(sdk)), ros_(std::move(ros)), steady_(std::move(steady)) {}

std::pair<Stamp, Stamp> SensorClock::sample_host() {
    Stamp span = std::numeric_limits<Stamp>::max();
    std::pair<Stamp, Stamp> best;
    for (int i = 0; i < 3; ++i) {
        Stamp before = steady_(), ros = ros_(), after = steady_();
        if (after - before < span) {
            span = after - before;
            best = {ros, before + span / 2};
        }
    }
    return best;
}

Stamp SensorClock::convert(Stamp raw, bool imu) {
    Stamp now = steady_();
    if (!syncs_ || now - last_sync_ >= 100000000) {
        Stamp span = std::numeric_limits<Stamp>::max();
        for (int i = 0; i < 5; ++i) {
            Stamp before = ros_(), sdk = sdk_(), after = ros_();
            if (std::abs(after - before) < span) {
                span = std::abs(after - before);
                offset_ = before + (after - before) / 2 - sdk;
            }
        }
        uncertainty_ = span / 2;
        last_sync_ = now;
        ++syncs_;
    }
    const auto [ros, mono] = sample_host();
    if (imu) {
        if (offsets_.empty()) anchor_ = std::min(anchor_.value_or(mono - raw), mono - raw);
        imu_offset_ = *anchor_ + ros - mono;
        Stamp mapped = raw + imu_offset_ - margin_;
        if (last_mapped_ && mapped <= last_mapped_) ++regressions_;
        last_mapped_ = mapped;
        return mapped;
    }
    ahead_ = std::max(ahead_, raw + offset_ - ros);
    return raw + offset_ - ahead_ - margin_;
}

Stamp SensorClock::image(Stamp sdk_ns, const std::optional<Sample>& paired) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!sdk_) return sdk_ns;  // SVO contains absolute timestamps.
    Stamp stamp = convert(sdk_ns, false);
    if (paired && paired->sdk_ns > 0) {
        const auto [ros, mono] = sample_host();
        Stamp offset = stamp + margin_ - ros + mono - paired->sdk_ns;
        if (!offsets_.empty() && std::abs(offset - *anchor_) > 50000000) {
            offsets_.clear();
            ++epoch_;
        }
        offsets_.push_back(offset);
        if (offsets_.size() > 31) offsets_.pop_front();
        ++pairs_;
        anchor_ = median(offsets_);
        imu_offset_ = *anchor_ + ros - mono;
    }
    return stamp;
}

std::vector<std::pair<Stamp, Sample>> SensorClock::imu(const Sample& sample) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::pair<Stamp, Sample>> ready;
    if (sample.sdk_ns <= 0) return ready;
    if (active_epoch_ != epoch_) {
        active_epoch_ = epoch_;
        pending_[sample.sdk_ns] = sample;
        for (const auto& [raw, item] : pending_) {
            ready.emplace_back(convert(raw, true), item);
            last_raw_ = raw;
        }
    } else if (sample.sdk_ns <= last_raw_) {
        if (sdk_ && sample.sdk_ns < last_raw_) {
            pending_[sample.sdk_ns] = sample;
            if (pending_.size() > 1000) pending_.erase(pending_.begin());
        }
        return ready;
    } else {
        last_raw_ = sample.sdk_ns;
        ready.emplace_back(sdk_ ? convert(last_raw_, true) : last_raw_, sample);
    }
    pending_.clear();
    return ready;
}

Json::Value SensorClock::snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    Json::Value value;
    if (!sdk_) return value;
    value["offset_ns"] = Json::Int64(offset_);
    value["imu_offset_ns"] = Json::Int64(imu_offset_);
    if (anchor_) value["imu_to_monotonic_ns"] = Json::Int64(*anchor_);
    value["margin_ns"] = Json::Int64(margin_);
    value["sensor_ahead_ns"] = Json::Int64(ahead_);
    value["uncertainty_ns"] = Json::Int64(uncertainty_);
    value["sync_count"] = syncs_;
    value["frame_pair_count"] = pairs_;
    value["imu_epoch"] = epoch_;
    value["imu_regression_count"] = regressions_;
    return value;
}

}  // namespace tinynav::zed
