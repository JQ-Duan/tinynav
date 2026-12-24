#pragma once

#include "infrastructure/inference/inference_session.hpp"
#include "maps/keyframe.hpp"

#include <functional>
#include <memory>

namespace tinynav::mapping {

// Single owner, synchronous. Session and callback captures must outlive the
// builder/localizer. A null DINO session selects the CPU patch vocabulary.
struct Config {
    infrastructure::InferenceSession* dino{};
    std::function<std::vector<frontend::FeatureMatch>(
        const frontend::FeatureSet& reference, const frontend::FeatureSet& current)> match;
};

// The target directory must not exist. On success finish() publishes a complete
// map. Destruction without finish() cancels the build, including sidecar writes.
class Builder {
public:
    Builder(const std::string& new_map_directory, Config config);
    ~Builder();
    // T_map_camera here is the raw odometry pose of this keyframe.
    void add(const maps::Keyframe& frame, const cv::Mat& left_gray, double baseline_m);
    // Optional colour evidence can arrive after the stereo pass.
    void color(std::int64_t stamp_ns, const cv::Mat& bgr, const std::vector<float>& semantic = {});
    void color_calibration(const std::optional<cv::Matx33d>& K, const std::optional<cv::Matx44d>& left_from_rgb);
    void odometry(std::int64_t stamp_ns, const cv::Matx44d& pose, const cv::Vec3d& velocity);
    void finish();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Localizer {
public:
    Localizer(const std::string& map_directory, Config config);
    ~Localizer();
    // T_map_camera, or no value if PnP has insufficient geometric support.
    std::optional<cv::Matx44d> locate(const maps::Keyframe& live, const cv::Mat& left_gray);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tinynav::mapping
