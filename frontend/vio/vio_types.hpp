#pragma once

#include "frontend/features/feature_types.hpp"
#include "frontend/sensors/data_preparer.hpp"
#include "types/nav_state.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace tinynav::frontend {

struct InitializerConfig {
    std::size_t min_samples{200};
    std::size_t max_samples{2000};
    TimestampNs min_duration_ns{1'000'000'000};
    TimestampNs max_sample_gap_ns{50'000'000};
    TimestampNs max_sample_age_ns{50'000'000};
    double max_accel_std_mps2{0.15};
    double max_gyro_std_radps{0.01};
    double max_mean_gyro_radps{0.15};
    double gravity_magnitude_tolerance_mps2{0.75};
    ImuBias initial_bias;
    // October ZED initialization: forward is +X; estimate only the radial
    // component of the residual accelerometer bias from stationary readings.
    bool legacy_camera_axes{};
};

struct ImuNoiseConfig {
    double accel_noise_density{0.50};
    double gyro_noise_density{0.50};
    double accel_bias_random_walk{0.001};
    double gyro_bias_random_walk{0.0001};
    double integration_sigma{0.0001};
    double bias_integration_sigma{1.0};  // Original GTSAM BiasAccOmegaInit default.
};

struct OptimizerConfig {
    int max_iterations{3};
    std::size_t min_tracks{6};
    double pixel_sigma{1.0};
    double pose_prior_sigma{0.1};
    double accel_bias_prior_sigma{0.1};
    double gyro_bias_prior_sigma{0.01};
    double max_accel_bias_mps2{5.0};
    double max_gyro_bias_radps{0.5};
    double max_accel_bias_change_mps2{0.5};
    double max_gyro_bias_change_radps{0.05};
};

struct KeyframeConfig {
    double translation_threshold_m{0.1};
    double rotation_threshold_deg{0.1};
    TimestampNs max_interval_ns{3'000'000'000};
};

struct VioConfig {
    std::size_t window_capacity{5};
    std::size_t max_pending_imu_samples{16384};
    double gravity_mps2{9.81};
    // Required explicitly, including identity when appropriate. Maps camera
    // coordinates to the IMU measurement frame; clock sync does not supply it.
    std::optional<cv::Matx44d> T_imu_camera;
    std::string imu_frame_id;  // Empty adopts the first accepted frame's ID.
    std::optional<TimestampNs> max_imu_gap_ns;
    std::optional<double> max_speed_mps;
    InitializerConfig initializer;
    ImuNoiseConfig imu_noise;
    OptimizerConfig optimizer;
    KeyframeConfig keyframe;
};

struct WindowFrame {
    NavState state;
    FeatureSet features;
    StereoCalibration calibration;
    cv::Mat depth_meters;
    cv::Mat depth_valid_mask;
};

struct ImuEdge {
    std::uint64_t from_frame_id{};
    std::uint64_t to_frame_id{};
    // Raw, ordered samples, including interval brackets. Kept for reintegration
    // with the current optimized bias, even across discarded non-keyframes.
    std::vector<PreparedImuSample> samples;
};

struct VisualLink {
    std::uint64_t reference_frame_id{};
    std::uint64_t current_frame_id{};
    std::vector<FeatureMatch> inlier_matches;
};

struct WindowData {
    std::vector<WindowFrame> frames;
    std::vector<ImuEdge> imu_edges;
    std::vector<VisualLink> visual_links;
};

struct TrackObservation {
    std::uint64_t frame_id{};
    std::size_t feature_index{};
    cv::Point2f pixel;
    double depth_m{};
};

struct FeatureTrack {
    std::vector<TrackObservation> observations;
};

struct OptimizationStatistics {
    std::size_t frame_count{};
    std::size_t track_count{};
    std::size_t factor_count{};
    double initial_error{};
    double final_error{};
};

enum class OptimizationStatus { Ready, InvalidInput, InsufficientTracks, ImuUnavailable, Failed };

struct OptimizationResult {
    OptimizationStatus status{OptimizationStatus::InvalidInput};
    std::vector<NavState> states;
    OptimizationStatistics statistics;
    std::string detail;
};

enum class VioStatus {
    WaitingForInitialization,
    Initialized,
    Tracking,
    ImuOnly,
    InvalidInput,
    ImuUnavailable,
    OptimizationFailed,
};

struct VioResult {
    VioStatus status{VioStatus::InvalidInput};
    // Accepted means the timestamp/IMU interval was consumed. Caller can commit
    // FrameAssembler. Waiting/error without acceptance must not advance it.
    bool accepted{};
    bool keyframe_selected{};
    // A discontinuous IMU prediction can advance the integration boundary
    // without being suitable for external publication.
    bool publishable{true};
    std::optional<NavState> state;
    std::optional<cv::Matx44d> T_world_camera;
    OptimizationStatistics optimization;
    std::string detail;
};

}  // namespace tinynav::frontend
