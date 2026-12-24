#include "runtime/session.hpp"
#ifdef TINYNAV_TENSORRT
#include "infrastructure/inference/tensorrt_session.hpp"
#endif

namespace tinynav::runtime {

std::filesystem::path Options::plan(const std::string& stem) const {
#if defined(__aarch64__)
    return models / (stem + "_aarch64.plan");
#elif defined(__x86_64__)
    return models / (stem + "_x86_64.plan");
#else
    return models / (stem + ".plan");
#endif
}

Session::Session(const Options& o) : pipeline(o.pipeline), options_(o) {}

mapping::Config Session::mapping_config() {
#ifdef TINYNAV_TENSORRT
    if (!options_.pipeline.cpu_orb && !dino_) {
        dino_ = std::make_unique<infrastructure::TensorRtSession>(
            options_.plan("dinov2_base_224x224_fp16").string());
    }
#endif
    return {dino_.get(), [this](const auto& a, const auto& b) { return pipeline.match(a,b); }};
}

maps::Keyframe keyframe(const frontend::Output& o) {
    if (o.estimate.status == frontend::VioStatus::ImuOnly)
        throw std::logic_error("Cannot use an IMU-only frame for mapping");
    return {o.estimate.T_world_camera.value(), o.frame.depth_meters,
            o.visual.current_features.value(), std::nullopt};
}

cv::Vec3d camera_velocity(const frontend::Prediction& p, const cv::Matx44d& extrinsic) {
    const cv::Vec3d offset(extrinsic(0,3), extrinsic(1,3), extrinsic(2,3));
    return p.state.velocity_world_mps +
           p.state.T_world_imu.get_minor<3,3>(0,0) * p.angular_velocity_radps.cross(offset);
}

void Session::select(const std::string& path) {
    localizer_.reset();
    directory_.clear();
    last_attempt_.reset();
    fixes_ = 0;
    if (path.empty()) return;
    auto directory = std::filesystem::canonical(path).string();
    localizer_ = std::make_unique<mapping::Localizer>(directory, mapping_config());
    directory_ = std::move(directory);
}

std::optional<cv::Matx44d> Session::locate(const frontend::Output& frame) {
    if (!localizer_ || frame.estimate.status == frontend::VioStatus::ImuOnly) return {};
    const auto now = frame.frame.timestamp_ns;
    if (last_attempt_ && now - *last_attempt_ < 1'000'000'000) return {};
    last_attempt_ = now;
    auto pose = localizer_->locate(keyframe(frame),frame.frame.left_gray);
    if (pose) ++fixes_;
    return pose;
}

}  // namespace tinynav::runtime
