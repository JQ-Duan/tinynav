#include "runtime/application.hpp"
#include "runtime/replay.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace tinynav::runtime {
namespace {
namespace fs = std::filesystem;

struct Options {
    frontend::PipelineConfig pipeline;
    fs::path models{"models"};
    std::string command, bag, csv;
};

void help() {
    std::cout << "tinynav replay --bag DIR [--csv NEW_FILE]\n"
              << "  --model-dir DIR | --orb   TensorRT plans or CPU ORB\n"
              << "  --hz HZ                   visual update limit (default 4)\n"
              << "  --integer-depth-scale N   metres per 16UC1 unit\n"
              << "  --extrinsic FILE          4x4 row-major T_imu_camera (metres)\n"
              << "  --legacy-axes             coincident IMU and camera axes\n";
}

double number(const std::string& s) {
    std::size_t pos = 0;
    double x = std::stod(s, &pos);
    if (pos != s.size() || !std::isfinite(x)) throw std::invalid_argument("Invalid number " + s);
    return x;
}

Options parse(const std::vector<std::string>& args) {
    Options o;
    o.command = args.at(1);
    if (o.command != "replay") throw std::invalid_argument("Unknown command " + o.command);
    auto& p = o.pipeline;
    for (std::size_t i = 2; i < args.size(); ++i) {
        const auto& key = args.at(i);
        auto value = [&]() -> const std::string& {
            if (++i >= args.size() || args[i].empty()) throw std::invalid_argument("Missing value for " + key);
            return args[i];
        };
        if (key == "--bag") o.bag = value();
        else if (key == "--csv") o.csv = value();
        else if (key == "--orb") p.cpu_orb = true;
        else if (key == "--model-dir") o.models = value();
        else if (key == "--integer-depth-scale") p.depth.integer_depth_scale = number(value());
        else if (key == "--hz") {
            auto hz = number(value());
            if (hz < 0.5 || hz > 120) throw std::invalid_argument("Expected 0.5..120 Hz");
            p.frame_period_ns = static_cast<std::int64_t>(1e9 / hz);
        } else if (key == "--legacy-axes" || key == "--extrinsic") {
            if (p.vio.T_imu_camera) throw std::invalid_argument("Specify one extrinsic");
            auto pose = cv::Matx44d::eye();
            if (key == "--extrinsic") {
                std::ifstream input(value());
                for (auto& x : pose.val)
                    if (!(input >> x)) throw std::invalid_argument("Expected 16 extrinsic entries");
                std::string extra;
                if (input >> extra) throw std::invalid_argument("Trailing extrinsic data");
            }
            p.vio.T_imu_camera = pose;
        } else throw std::invalid_argument("Unknown option " + key);
    }
    if (o.bag.empty()) throw std::invalid_argument("--bag DIR required");
    if (!p.vio.T_imu_camera) {
        std::cerr << "Offline replay assuming aligned legacy camera/IMU axes\n";
        p.vio.T_imu_camera = cv::Matx44d::eye();
    }
    p.superpoint = (o.models / "superpoint_fp16_dynamic_aarch64.plan").string();
    p.lightglue = (o.models / "lightglue_trt85_safe_fp16_aarch64.plan").string();
    return o;
}

int process_bag(const Options& o) {
    frontend::Pipeline pipe(o.pipeline);
    std::ofstream csv;
    if (!o.csv.empty()) {
        if (fs::exists(fs::symlink_status(o.csv))) throw std::invalid_argument("CSV already exists");
        csv.exceptions(std::ios::badbit | std::ios::failbit);
        csv.open(o.csv);
        csv << "stamp_ns,tracking,keyframe";
        for (int i=0; i<3; ++i) for (int j=0; j<4; ++j) csv << ",T" << i << j;
        csv << '\n' << std::setprecision(17);
    }
    int predictions = 0;
    pipe.odometry = [&](const frontend::Prediction&) { ++predictions; };
    pipe.frame_ready = [&](const frontend::Output& output) {
        const auto& v = output.estimate;
        if (csv.is_open()) {
            csv << output.frame.timestamp_ns << ',' << (v.status != frontend::VioStatus::ImuOnly)
                << ',' << v.keyframe_selected;
            for (int i=0; i<12; ++i) csv << ',' << v.T_world_camera->val[i];
            csv << '\n';
        }
    };
    replay(pipe, o.bag);
    if (csv.is_open()) csv.close();
    const auto& c = pipe.counters();
    std::cout << "images=" << c.images << " skipped=" << c.skipped << " initializing=" << c.waiting
              << " rejected=" << c.rejected << " tracking=" << c.tracking << " imu_only=" << c.degraded
              << " keyframes=" << c.keyframes << " predictions=" << predictions << '\n';
    if (!c.last_error.empty()) std::cerr << "Last diagnostic: " << c.last_error << '\n';
    return c.tracking > 1 ? 0 : 2;
}
}  // namespace

int run(const std::vector<std::string>& args) {
    if (args.size() < 2 || args.at(1) == "--help") { help(); return 0; }
    cv::setNumThreads(1);
    auto o = parse(args);
    return process_bag(o);
}
}  // namespace tinynav::runtime
