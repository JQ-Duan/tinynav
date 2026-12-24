#pragma once

#include "camera.hpp"

#include <deque>
#include <map>
#include <mutex>
#include <vector>

namespace tinynav::zed {

constexpr double radians = 0.01745329251994329577;

Stamp steady_ns();
Pose navigation_pose(const Pose& optical);

struct TrackingResult {
    std::optional<Pose> accepted;
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    bool keyframe = false;
    std::string rejection;
};

class TrackingGuard {
public:
    explicit TrackingGuard(Options options) : limits_(std::move(options)) {}
    TrackingResult update(const Pose& raw, Stamp stamp, int confidence);
    const Pose& alignment() const { return alignment_; }
private:
    bool stable(const Pose& from, const Pose& to, Stamp dt) const;
    Options limits_;
    int recovery_ = 0, tilt_recovery_ = 0;
    Stamp raw_ns_ = 0, accepted_ns_ = 0, key_ns_ = 0;
    Pose alignment_ = Pose::Identity();
    std::optional<Pose> raw_, accepted_, key_;
};

// Camera IMAGE and CURRENT IMU samples can belong to distinct clock epochs.
// Pair IMAGE/IMU samples and anchor to a monotonic clock before mapping to ROS.
class SensorClock {
public:
    using Clock = std::function<Stamp()>;
    SensorClock(Clock sdk, Clock ros, Clock steady = steady_ns);
    Stamp image(Stamp sdk_ns, const std::optional<Sample>& paired);
    std::vector<std::pair<Stamp, Sample>> imu(const Sample& sample);
    Json::Value snapshot();
private:
    std::pair<Stamp, Stamp> sample_host();
    Stamp convert(Stamp raw, bool imu);
    Clock sdk_, ros_, steady_;
    std::mutex mutex_;
    static constexpr Stamp margin_ = 2000000;
    Stamp last_sync_ = 0, offset_ = 0, uncertainty_ = 0, ahead_ = 0, imu_offset_ = 0;
    Stamp last_raw_ = 0, last_mapped_ = 0;
    std::optional<Stamp> anchor_;
    int epoch_ = 0, active_epoch_ = 0, pairs_ = 0, syncs_ = 0, regressions_ = 0;
    std::deque<Stamp> offsets_;
    std::map<Stamp, Sample> pending_;
};

}  // namespace tinynav::zed
