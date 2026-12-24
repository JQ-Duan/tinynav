#pragma once
#include "runtime/replay.hpp"
#include "mapping/mapping.hpp"
#include <filesystem>

namespace tinynav::runtime {

struct Options {
    frontend::PipelineConfig pipeline;
    std::filesystem::path models{"models"};
    std::filesystem::path plan(const std::string& stem) const;
    std::string command, bag, csv, map, output;
    std::string root{"tinynav_db_cpp"}, site, robot{"pi_plus"}, address{"127.0.0.1"};
    int port{8000};
    bool motion{};
};

class Session {
public:
    explicit Session(const Options& options);
    frontend::Pipeline pipeline;
    mapping::Config mapping_config();
    // An empty directory explicitly disables map alignment.
    void select(const std::string& path);
    std::optional<cv::Matx44d> locate(const frontend::Output& frame);
    const std::string& directory() const { return directory_; }
    std::size_t fixes() const { return fixes_; }
private:
    Options options_;
    std::unique_ptr<infrastructure::InferenceSession> dino_;
    std::unique_ptr<mapping::Localizer> localizer_;
    std::string directory_;
    std::optional<std::int64_t> last_attempt_;
    std::size_t fixes_{};
};

maps::Keyframe keyframe(const frontend::Output& frame);
cv::Vec3d camera_velocity(const frontend::Prediction& p, const cv::Matx44d& extrinsic);
int process_bag(const Options& o, Progress progress = {});

}  // namespace tinynav::runtime
