#include "frontend/vio/window_optimizer.hpp"

#include "frontend/vio/imu_preintegrator.hpp"

#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam_unstable/slam/SmartStereoProjectionPoseFactor.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace tinynav::frontend {
namespace {

using gtsam::symbol_shorthand::B;
using gtsam::symbol_shorthand::V;
using gtsam::symbol_shorthand::X;

bool finite_vector(const cv::Vec3d& vector) {
    return std::isfinite(vector[0]) && std::isfinite(vector[1]) && std::isfinite(vector[2]);
}

bool valid_pose(const cv::Matx44d& transform) {
    for (const auto value : transform.val) if (!std::isfinite(value)) return false;
    if (std::abs(transform(3, 0)) > 1e-9 || std::abs(transform(3, 1)) > 1e-9 ||
        std::abs(transform(3, 2)) > 1e-9 || std::abs(transform(3, 3) - 1) > 1e-9) return false;
    const cv::Matx33d rotation(transform(0, 0), transform(0, 1), transform(0, 2),
                             transform(1, 0), transform(1, 1), transform(1, 2),
                             transform(2, 0), transform(2, 1), transform(2, 2));
    return cv::norm(cv::Mat(rotation.t() * rotation - cv::Matx33d::eye())) < 1e-6 &&
           std::abs(cv::determinant(cv::Mat(rotation)) - 1) < 1e-6;
}

bool bounded_state(const NavState& state, const OptimizerConfig& config) {
    return valid_pose(state.T_world_imu) && finite_vector(state.velocity_world_mps) &&
           finite_vector(state.bias.accelerometer_mps2) && finite_vector(state.bias.gyroscope_radps) &&
           cv::norm(state.bias.accelerometer_mps2) <= config.max_accel_bias_mps2 &&
           cv::norm(state.bias.gyroscope_radps) <= config.max_gyro_bias_radps;
}

gtsam::Vector3 native_vector(const cv::Vec3d& value) {
    return gtsam::Vector3(value[0], value[1], value[2]);
}

gtsam::Pose3 native_pose(const cv::Matx44d& transform) {
    gtsam::Matrix3 rotation;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) rotation(row, column) = transform(row, column);
    }
    return gtsam::Pose3(gtsam::Rot3(rotation),
                        gtsam::Point3(transform(0, 3), transform(1, 3), transform(2, 3)));
}

gtsam::imuBias::ConstantBias native_bias(const ImuBias& bias) {
    return gtsam::imuBias::ConstantBias(native_vector(bias.accelerometer_mps2),
                                       native_vector(bias.gyroscope_radps));
}

void validate_frame(const WindowFrame& frame, const OptimizerConfig& config) {
    validate_features(frame.features);
    if (!bounded_state(frame.state, config) || frame.features.frame_id != frame.state.frame_id ||
        frame.features.timestamp_ns != frame.state.timestamp_ns ||
        frame.features.image_size.width != static_cast<int>(frame.calibration.width) ||
        frame.features.image_size.height != static_cast<int>(frame.calibration.height) ||
        !std::isfinite(frame.calibration.baseline_m) || frame.calibration.baseline_m <= 0 ||
        frame.depth_meters.dims != 2 || frame.depth_meters.type() != CV_32FC1 ||
        frame.depth_meters.size() != frame.features.image_size ||
        frame.depth_valid_mask.dims != 2 || frame.depth_valid_mask.type() != CV_8UC1 ||
        frame.depth_valid_mask.size() != frame.features.image_size) {
        throw std::invalid_argument("Invalid VIO window frame/state/calibration");
    }
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(frame.calibration.left_intrinsics.val[i]) ||
            std::abs(frame.calibration.left_intrinsics.val[i] - frame.features.intrinsics.val[i]) > 1e-9) {
            throw std::invalid_argument("Feature and window camera intrinsics disagree");
        }
    }
}

}  // namespace

WindowOptimizer::WindowOptimizer(const VioConfig& config) : config_(config) {
    const auto& settings = config_.optimizer;
    if (!config_.T_imu_camera || !valid_pose(*config_.T_imu_camera) ||
        config_.window_capacity < 2 || settings.max_iterations <= 0 || settings.min_tracks == 0 ||
        !std::isfinite(config_.gravity_mps2) || config_.gravity_mps2 <= 0) {
        throw std::invalid_argument("VIO optimizer requires valid limits, gravity, and T_imu_camera");
    }
    for (double value : {settings.pixel_sigma, settings.pose_prior_sigma,
                         settings.accel_bias_prior_sigma, settings.gyro_bias_prior_sigma,
                         settings.max_accel_bias_mps2, settings.max_gyro_bias_radps,
                         settings.max_accel_bias_change_mps2, settings.max_gyro_bias_change_radps}) {
        if (!std::isfinite(value) || value <= 0) throw std::invalid_argument("VIO optimizer sigmas/bias limits must be positive");
    }
    // Validate IMU noise and gap configuration before accepting this object.
    const ImuPreintegrator integrator(config_.imu_noise, config_.gravity_mps2, config_.max_imu_gap_ns);
    (void)integrator;
}

WindowOptimizer::~WindowOptimizer() = default;

OptimizationResult WindowOptimizer::optimize(const WindowData& window,
                                            const std::vector<FeatureTrack>& tracks) const {
    OptimizationResult output;
    output.statistics.frame_count = window.frames.size();
    output.statistics.track_count = tracks.size();
    try {
        const auto size = window.frames.size();
        if (size < 2 || size > config_.window_capacity || window.imu_edges.size() != size - 1) {
            throw std::invalid_argument("VIO requires 2..capacity frames and one IMU edge per adjacent pair");
        }
        std::map<std::uint64_t, std::size_t> frame_indices;
        for (std::size_t i = 0; i < size; ++i) {
            validate_frame(window.frames[i], config_.optimizer);
            const auto& state = window.frames[i].state;
            if (!frame_indices.emplace(state.frame_id, i).second ||
                (i != 0 && state.timestamp_ns <= window.frames[i - 1].state.timestamp_ns)) {
                throw std::invalid_argument("Window frame IDs must be unique and timestamps strictly increasing");
            }
        }
        if (tracks.size() < config_.optimizer.min_tracks) {
            output.status = OptimizationStatus::InsufficientTracks;
            output.detail = "Not enough visual tracks for joint VIO optimization";
            return output;
        }
        gtsam::NonlinearFactorGraph graph;
        gtsam::Values initial;
        const auto pose_noise = gtsam::noiseModel::Isotropic::Sigma(6, config_.optimizer.pose_prior_sigma);
        gtsam::Vector6 bias_sigmas;
        bias_sigmas << config_.optimizer.accel_bias_prior_sigma,
                       config_.optimizer.accel_bias_prior_sigma,
                       config_.optimizer.accel_bias_prior_sigma,
                       config_.optimizer.gyro_bias_prior_sigma,
                       config_.optimizer.gyro_bias_prior_sigma,
                       config_.optimizer.gyro_bias_prior_sigma;
        const auto bias_noise = gtsam::noiseModel::Diagonal::Sigmas(bias_sigmas);
        const ImuPreintegrator integrator(config_.imu_noise, config_.gravity_mps2, config_.max_imu_gap_ns);
        for (std::size_t i = 0; i < size; ++i) {
            const auto& state = window.frames[i].state;
            const auto pose = native_pose(state.T_world_imu);
            const auto bias = native_bias(state.bias);
            initial.insert(X(i), pose);
            initial.insert(V(i), native_vector(state.velocity_world_mps));
            initial.insert(B(i), bias);
            if (i == 0) {
                graph.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(X(i), pose, pose_noise);
                graph.emplace_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(B(i), bias, bias_noise);
            }
            if (i + 1 == size) continue;
            const auto& next = window.frames[i + 1].state;
            const auto& edge = window.imu_edges[i];
            if (edge.from_frame_id != state.frame_id || edge.to_frame_id != next.frame_id) {
                throw std::invalid_argument("IMU edge does not connect its adjacent window frames");
            }
            const auto integration = integrator.integrate(edge.samples, state.timestamp_ns,
                                                         next.timestamp_ns, state.bias);
            if (integration.status != ImuIntegrationStatus::Ready || !integration.measurement) {
                output.status = OptimizationStatus::ImuUnavailable;
                output.detail = integration.detail;
                return output;
            }
            graph.emplace_shared<gtsam::CombinedImuFactor>(X(i), V(i), X(i + 1), V(i + 1),
                                                           B(i), B(i + 1), *integration.measurement);
        }

        const auto visual_noise = gtsam::noiseModel::Isotropic::Sigma(3, config_.optimizer.pixel_sigma);
        gtsam::SmartStereoProjectionParams smart_parameters;
        // GTSAM 4.2's default can throw a string literal when an intermediate
        // solution loses triangulation. Suppress this factor during that step.
        // The accepted solution is still checked for every valid point below.
        smart_parameters.degeneracyMode = gtsam::ZERO_ON_DEGENERACY;
        std::vector<gtsam::Cal3_S2Stereo::shared_ptr> calibrations;
        for (const auto& frame : window.frames) {
            const auto& k = frame.features.intrinsics;
            calibrations.emplace_back(new gtsam::Cal3_S2Stereo(k(0, 0), k(1, 1), 0,
                                                               k(0, 2), k(1, 2), frame.calibration.baseline_m));
        }
        std::set<std::pair<std::uint64_t, std::size_t>> used_observations;
        std::vector<gtsam::SmartStereoProjectionPoseFactor::shared_ptr> visual_factors;
        std::size_t latest_frame_tracks = 0;
        for (const auto& track : tracks) {
            if (track.observations.size() < 2) throw std::invalid_argument("Each visual track needs two distinct frames");
            gtsam::SmartStereoProjectionPoseFactor::shared_ptr factor(
                new gtsam::SmartStereoProjectionPoseFactor(visual_noise, smart_parameters,
                                                            native_pose(*config_.T_imu_camera)));
            std::set<std::uint64_t> used_frames;
            for (const auto& observation : track.observations) {
                const auto found = frame_indices.find(observation.frame_id);
                if (found == frame_indices.end() || !used_frames.insert(observation.frame_id).second ||
                    !used_observations.emplace(observation.frame_id, observation.feature_index).second) {
                    throw std::invalid_argument("Duplicate or unknown visual track observation");
                }
                const auto frame_index = found->second;
                const auto& frame = window.frames[frame_index];
                const auto feature_index = observation.feature_index;
                if (feature_index >= frame.features.keypoints.size() || !frame.features.valid[feature_index] ||
                    !std::isfinite(observation.pixel.x) || !std::isfinite(observation.pixel.y) ||
                    !std::isfinite(observation.depth_m) || observation.depth_m <= 0 ||
                    cv::norm(observation.pixel - frame.features.keypoints[feature_index]) > 1e-5) {
                    throw std::invalid_argument("Invalid visual track pixel/depth/index");
                }
                const int u = static_cast<int>(observation.pixel.x);
                const int v = static_cast<int>(observation.pixel.y);
                const float sampled_depth = frame.depth_meters.at<float>(v, u);
                if (!frame.depth_valid_mask.at<std::uint8_t>(v, u) || !std::isfinite(sampled_depth) ||
                    sampled_depth <= 0 || std::abs(sampled_depth - observation.depth_m) >
                        1e-5 * std::max(1.0, observation.depth_m)) {
                    throw std::invalid_argument("Track depth does not match its frame's valid depth sample");
                }
                const double disparity = frame.features.intrinsics(0, 0) * frame.calibration.baseline_m /
                                         observation.depth_m;
                if (!std::isfinite(disparity) || disparity < 0.1) {
                    throw std::invalid_argument("Invalid virtual stereo disparity");
                }
                factor->add(gtsam::StereoPoint2(observation.pixel.x, observation.pixel.x - disparity,
                                                observation.pixel.y), X(frame_index), calibrations[frame_index]);
            }
            // A smart factor may silently contribute zero for failed
            // triangulation. Such a track is not usable visual evidence.
            const double error = factor->error(initial);
            if (!std::isfinite(error) || !factor->point().valid()) continue;
            if (used_frames.count(window.frames.back().state.frame_id)) ++latest_frame_tracks;
            graph.push_back(factor);
            visual_factors.push_back(std::move(factor));
        }
        output.statistics.track_count = visual_factors.size();
        if (latest_frame_tracks < config_.optimizer.min_tracks) {
            output.status = OptimizationStatus::InsufficientTracks;
            output.detail = "Too few valid triangulated tracks observe the latest frame";
            return output;
        }
        output.statistics.factor_count = graph.size();
        output.statistics.initial_error = graph.error(initial);
        if (!std::isfinite(output.statistics.initial_error)) {
            output.status = OptimizationStatus::Failed;
            output.detail = "Initial VIO graph error is not finite";
            return output;
        }
        gtsam::LevenbergMarquardtParams parameters;
        parameters.setMaxIterations(config_.optimizer.max_iterations);
        parameters.setVerbosityLM("SILENT");
        const auto solution = gtsam::LevenbergMarquardtOptimizer(graph, initial, parameters).optimize();
        output.statistics.final_error = graph.error(solution);
        for (const auto& factor : visual_factors) {
            if (!factor->point().valid()) {
                output.status = OptimizationStatus::Failed;
                output.detail = "Optimization invalidated a visual track's triangulation";
                return output;
            }
        }
        if (!std::isfinite(output.statistics.final_error) ||
            output.statistics.final_error > output.statistics.initial_error +
                1e-8 * std::max(1.0, output.statistics.initial_error)) {
            output.status = OptimizationStatus::Failed;
            output.detail = "VIO optimization did not produce a finite, non-increasing objective";
            return output;
        }
        std::vector<NavState> states;
        states.reserve(size);
        for (std::size_t i = 0; i < size; ++i) {
            NavState state = window.frames[i].state;
            const auto pose = solution.at<gtsam::Pose3>(X(i)).matrix();
            const auto velocity = solution.at<gtsam::Vector3>(V(i));
            const auto bias = solution.at<gtsam::imuBias::ConstantBias>(B(i));
            for (int row = 0; row < 4; ++row) {
                for (int column = 0; column < 4; ++column) state.T_world_imu(row, column) = pose(row, column);
            }
            for (int axis = 0; axis < 3; ++axis) {
                state.velocity_world_mps[axis] = velocity[axis];
                state.bias.accelerometer_mps2[axis] = bias.accelerometer()[axis];
                state.bias.gyroscope_radps[axis] = bias.gyroscope()[axis];
            }
            if (!bounded_state(state, config_.optimizer)) {
                output.status = OptimizationStatus::Failed;
                output.detail = "Optimized VIO state is non-finite or exceeds configured bias limits";
                return output;
            }
            const auto& previous_bias = window.frames[i].state.bias;
            if (cv::norm(state.bias.accelerometer_mps2 - previous_bias.accelerometer_mps2) >
                    config_.optimizer.max_accel_bias_change_mps2 ||
                cv::norm(state.bias.gyroscope_radps - previous_bias.gyroscope_radps) >
                    config_.optimizer.max_gyro_bias_change_radps) {
                output.status = OptimizationStatus::Failed;
                output.detail = "Optimized IMU bias changed beyond the configured per-solve limit";
                return output;
            }
            states.push_back(state);
        }
        output.states = std::move(states);
        output.status = OptimizationStatus::Ready;
    } catch (const std::invalid_argument& error) {
        output.status = OptimizationStatus::InvalidInput;
        output.detail = error.what();
    } catch (const std::exception& error) {
        output.status = OptimizationStatus::Failed;
        output.detail = error.what();
    }
    return output;
}

}  // namespace tinynav::frontend
