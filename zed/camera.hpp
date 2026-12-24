#pragma once

#include <Eigen/Geometry>
#include <json/json.h>
#include <opencv2/core/mat.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace tinynav::zed {

using Stamp = std::int64_t;
using Pose = Eigen::Isometry3d;
using Triple = std::array<double, 3>;
using Covariance = std::array<double, 9>;

struct Options {
    std::string resolution = "VGA", depth_mode = "PERFORMANCE", tracking_mode = "GEN_1";
    std::string svo, raw_evidence_dir;
    bool publish_color = false, sensor_only = false;
    int fps = 30, output_width = 0, output_height = 0;
    double min_depth = 0.2, max_depth = 20.0;
    double keyframe_translation = 0.03, keyframe_rotation_deg = 1.0;
    int min_pose_confidence = 0, tracking_recovery_frames = 10;
    double max_tracking_step = 0.50, max_tracking_speed = 2.0;
    double max_tracking_angular_speed = 4.0, max_camera_tilt_deg = 65.0;
    void validate() const;
};

struct Lens { double fx, fy, cx, cy; };
struct Information {
    int width = 0, height = 0;
    double baseline_m = 0, imu_hz = 0;
    Lens left{}, right{};
    Json::Value metadata;
};

struct Sample {
    Stamp sdk_ns = 0;
    Triple acceleration{}, angular_deg{};
    Covariance accel_cov{}, angular_cov_deg{};
    struct Raw { Triple acceleration, angular_deg; };
    std::optional<Raw> raw;
};

struct Frame {
    Stamp sdk_ns = 0, stamp_ns = 0;
    // The frame must own its images after grab() returns.
    cv::Mat left, right, depth, bgr, confidence;
    std::optional<Sample> paired_imu;
    std::optional<Pose> image_pose;
    Stamp pose_ns = 0;
    int pose_confidence = 0;
    std::string tracking_state;
    Json::Value tracking_details, stats, settings;
};

enum class Result { frame, retry, eof };

struct RecordingStatus {
    bool recording, status;
    std::uint64_t encoded, ingested;
};

class Camera {
public:
    virtual ~Camera() = default;
    virtual Information open(const Options& options) = 0;
    virtual Stamp now() = 0;
    // The IMU poller runs independently of the frame capture thread.
    virtual std::optional<Sample> poll(bool raw) = 0;
    virtual Result grab(Frame& frame, bool confidence) = 0;
    virtual void start_recording(const std::string& path) = 0;
    virtual RecordingStatus recording_status() = 0;
    virtual void stop_recording() = 0;
};

std::unique_ptr<Camera> make_camera();

}  // namespace tinynav::zed
