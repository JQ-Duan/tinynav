#include "bridge.hpp"

#include <algorithm>
#include <iostream>
#include <set>

namespace {

rclcpp::NodeOptions legacy_options(const std::vector<std::string>& args) {
    rclcpp::NodeOptions options;
    const std::set<std::string> text{"resolution", "depth_mode", "tracking_mode", "svo", "raw_evidence_dir"};
    const std::set<std::string> integer{"fps", "output_width", "output_height",
                                        "min_pose_confidence", "tracking_recovery_frames"};
    const std::set<std::string> numeric{"min_depth", "max_depth", "keyframe_translation",
        "keyframe_rotation_deg", "max_tracking_step", "max_tracking_speed",
        "max_tracking_angular_speed", "max_camera_tilt_deg"};
    for (std::size_t i = 1; i < args.size(); ++i) {
        if (args[i].rfind("--", 0) != 0) throw std::invalid_argument("unexpected argument " + args[i]);
        auto name = args[i].substr(2);
        std::replace(name.begin(), name.end(), '-', '_');
        if (name == "publish_color" || name == "sensor_only") {
            options.append_parameter_override(name, true);
            continue;
        }
        if (++i == args.size()) throw std::invalid_argument("missing value for " + name);
        const auto& value = args[i];
        if (text.count(name)) {
            options.append_parameter_override(name, value);
            continue;
        }
        std::size_t used = 0;
        if (integer.count(name)) options.append_parameter_override(name, std::stoi(value, &used));
        else if (numeric.count(name)) options.append_parameter_override(name, std::stod(value, &used));
        else throw std::invalid_argument("unknown argument " + name);
        if (used != value.size()) throw std::invalid_argument("invalid number " + value);
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace tinynav::zed;
    try {
        const auto args = rclcpp::init_and_remove_ros_arguments(argc, argv);
        if (std::find(args.begin(), args.end(), "--help") != args.end()) {
            std::cout << "tinynav_zed [--sensor-only] [--publish-color] [--svo FILE] [--resolution VGA] "
                         "[--fps 30] [--depth-mode PERFORMANCE] [--tracking-mode GEN_1]\n"
                         "Use --sensor-only with TinyNav VIO. All flags also accept ROS parameters "
                         "with underscores in place of hyphens.\n";
        } else {
            auto node = std::make_shared<Bridge>(make_camera(), legacy_options(args));
            rclcpp::executors::SingleThreadedExecutor executor;
            executor.add_node(node);
            node->start();
            while (rclcpp::ok() && node->running()) executor.spin_once(std::chrono::milliseconds(100));
            node->finish();
        }
        if (rclcpp::ok()) rclcpp::shutdown();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "tinynav_zed: " << e.what() << '\n';
        if (rclcpp::ok()) rclcpp::shutdown();
        return 1;
    }
}
