#include "runtime/application.hpp"
#include "runtime/session.hpp"
#include "runtime/live.hpp"
#include "runtime/color.hpp"
#include <cstdlib>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace tinynav::runtime {
namespace {
namespace fs = std::filesystem;

void help() {
    std::cout << "tinynav replay --bag DIR [--csv NEW_FILE] [--map DIR]\n"
              << "tinynav map --bag DIR --output NEW_DIR\n"
              << "tinynav live [--map DIR] --extrinsic FILE | --legacy-axes\n"
              << "tinynav serve [live options] [--db DIR] [--site DIR] [--port N]\n"
              << "  --address IP              Web bind address (default 127.0.0.1)\n"
              << "  --robot NAME              platform profile (default pi_plus)\n"
              << "  --enable-motion           allow live commands (requires calibrated extrinsic)\n"
              << "  --model-dir DIR | --orb   TensorRT plans or CPU ORB\n"
              << "  --hz HZ                   visual update limit (default 4)\n"
              << "  --depth zed|retinify      registered metres or TensorRT stereo\n"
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
    if (auto root = std::getenv("TINYNAV_DB_PATH"); root && *root) o.root = root;
    if (auto site = std::getenv("TINYNAV_SITE"); site && *site) o.site = site;
    if (auto models = std::getenv("TINYNAV_MODEL_DIR"); models && *models) o.models = models;
    if (auto robot = std::getenv("ROBOT_TYPE"); robot && *robot) o.robot = robot;
    o.command = args.at(1);
    const bool online = o.command == "live" || o.command == "serve";
    bool calibrated = false;
    if (!online && o.command != "replay" && o.command != "map") throw std::invalid_argument("Unknown command " + o.command);
    auto& p = o.pipeline;
    auto frequency = [&](double hz) {
        if (hz < 0.5 || hz > 120) throw std::invalid_argument("Expected 0.5..120 Hz");
        p.frame_period_ns = static_cast<std::int64_t>(1e9 / hz);
    };
    auto depth = [&](const std::string& mode) {
        if (mode != "zed" && mode != "retinify") throw std::invalid_argument("Invalid depth mode");
        p.assembler.require_depth = mode == "zed";
    };
    if (auto mode = std::getenv("TINYNAV_DEPTH_SOURCE")) depth(mode);
    if (auto hz = std::getenv("TINYNAV_MAX_PERCEPTION_HZ")) frequency(number(hz));
    if (auto accel = std::getenv("TINYNAV_IMU_ACCEL_NOISE_DENSITY"))
        p.vio.imu_noise.accel_noise_density = number(accel);
    if (auto gyro = std::getenv("TINYNAV_IMU_GYRO_NOISE_DENSITY"))
        p.vio.imu_noise.gyro_noise_density = number(gyro);
    for (std::size_t i = 2; i < args.size(); ++i) {
        const auto& key = args.at(i);
        auto value = [&]() -> const std::string& {
            if (++i >= args.size() || args[i].empty()) throw std::invalid_argument("Missing value for " + key);
            return args[i];
        };
        if (key == "--bag") o.bag = value();
        else if (key == "--map") o.map = value();
        else if (key == "--output") o.output = value();
        else if (key == "--csv") o.csv = value();
        else if (key == "--enable-motion") o.motion = true;
        else if (key == "--db") o.root = value();
        else if (key == "--site") o.site = value();
        else if (key == "--address") o.address = value();
        else if (key == "--robot") o.robot = value();
        else if (key == "--port") {
            const double port = number(value());
            if (port < 1 || port > 65535 || std::floor(port) != port)
                throw std::invalid_argument("Invalid Web port");
            o.port = static_cast<int>(port);
        }
        else if (key == "--orb") p.cpu_orb = true;
        else if (key == "--model-dir") o.models = value();
        else if (key == "--depth") depth(value());
        else if (key == "--integer-depth-scale") p.depth.integer_depth_scale = number(value());
        else if (key == "--hz") frequency(number(value()));
        else if (key == "--legacy-axes" || key == "--extrinsic") {
            if (p.vio.T_imu_camera) throw std::invalid_argument("Specify one extrinsic");
            auto pose = cv::Matx44d::eye();
            if (key == "--extrinsic") {
                calibrated = true;
                std::ifstream input(value());
                for (auto& x : pose.val)
                    if (!(input >> x)) throw std::invalid_argument("Expected 16 extrinsic entries");
                std::string extra;
                if (input >> extra) throw std::invalid_argument("Trailing extrinsic data");
            }
            p.vio.T_imu_camera = pose;
        } else throw std::invalid_argument("Unknown option " + key);
    }
    if (online) {
        if (!p.vio.T_imu_camera) throw std::invalid_argument("Supply --extrinsic FILE or --legacy-axes");
        if (!o.bag.empty() || !o.csv.empty()) throw std::invalid_argument("Offline options with live input");
    }
    if (o.motion && (!online || !calibrated || p.cpu_orb))
        throw std::invalid_argument("Motion requires online mode, --extrinsic FILE and TensorRT");
    if (!online && o.bag.empty()) throw std::invalid_argument("--bag DIR required");
    if ((o.command == "map") != !o.output.empty() || (o.command == "map" && !o.map.empty()))
        throw std::invalid_argument("map requires --output NEW_DIR and cannot use --map");
    if (!p.vio.T_imu_camera) {
        std::cerr << "Offline replay assuming aligned legacy camera/IMU axes\n";
        p.vio.T_imu_camera = cv::Matx44d::eye();
    }
    if (!p.assembler.require_depth)
        p.retinify = o.plan("retinify_0_1_5_dynamic").string();
    p.vio.max_speed_mps = 2.0;
    if (!calibrated) {
        p.vio.initializer.legacy_camera_axes = true;
        p.vio.initializer.min_duration_ns = 1;  // 200 stationary samples at the device rate.
    }
    p.superpoint = o.plan("superpoint_fp16_dynamic").string();
    p.lightglue = o.plan("lightglue_trt85_safe_fp16").string();
    if (!p.cpu_orb && !fs::exists(p.lightglue) && fs::exists(o.plan("lightglue_fp16")))
        p.lightglue = o.plan("lightglue_fp16").string();
    return o;
}

}  // namespace

int process_bag(const Options& o, Progress progress) {
    Session session(o);
    auto& pipe = session.pipeline;
    std::unique_ptr<mapping::Builder> builder;
    if (!o.output.empty()) builder = std::make_unique<mapping::Builder>(o.output, session.mapping_config());
    if (!o.map.empty()) session.select(o.map);
    std::ofstream csv;
    if (!o.csv.empty()) {
        if (fs::exists(fs::symlink_status(o.csv))) throw std::invalid_argument("CSV already exists");
        csv.exceptions(std::ios::badbit | std::ios::failbit);
        csv.open(o.csv);
        csv << "stamp_ns,tracking,keyframe";
        for (int i=0; i<3; ++i) for (int j=0; j<4; ++j) csv << ",T" << i << j;
        csv << '\n' << std::setprecision(17);
    }
    std::set<std::int64_t> keyframes;
    int predictions = 0;
    pipe.odometry = [&](const frontend::Prediction& p) {
        ++predictions;
        const auto& extrinsic = o.pipeline.vio.T_imu_camera.value();
        if (builder) builder->odometry(p.state.timestamp_ns, p.state.T_world_imu * extrinsic,
                                       camera_velocity(p,extrinsic));
    };
    pipe.frame_ready = [&](const frontend::Output& output) {
        const auto& v = output.estimate;
        if (builder && v.keyframe_selected) {
            builder->add(keyframe(output), output.frame.left_gray, output.frame.calibration.baseline_m);
            keyframes.insert(output.frame.timestamp_ns);
        }
        session.locate(output);
        if (csv.is_open()) {
            csv << output.frame.timestamp_ns << ',' << (v.status != frontend::VioStatus::ImuOnly)
                << ',' << v.keyframe_selected;
            for (int i=0; i<12; ++i) csv << ',' << v.T_world_camera->val[i];
            csv << '\n';
        }
    };
    replay(pipe, o.bag, [&](float pct) { if (progress) progress(pct * .9f); });
    if (csv.is_open()) csv.close();
    const auto& c = pipe.counters();
    std::cout << "images=" << c.images << " skipped=" << c.skipped << " initializing=" << c.waiting
              << " rejected=" << c.rejected << " tracking=" << c.tracking << " imu_only=" << c.degraded
              << " keyframes=" << c.keyframes << " predictions=" << predictions << " fixes=" << session.fixes() << '\n';
    if (!c.last_error.empty()) std::cerr << "Last diagnostic: " << c.last_error << '\n';
    if (c.tracking < 2 || (!o.map.empty() && !session.fixes())) return 2;
    if (builder) {
        attach_color(o,*builder,std::move(keyframes),progress);
        builder->finish();
    }
    if (progress) progress(100.f);
    return 0;
}

int run(const std::vector<std::string>& args, int argc, char** argv) {
    if (args.size() < 2 || args.at(1) == "--help") { help(); return 0; }
    cv::setNumThreads(1);
    auto o = parse(args);
    if (o.command == "serve" || o.command == "live") return live(o,argc,argv);
    return process_bag(o);
}
}  // namespace tinynav::runtime
