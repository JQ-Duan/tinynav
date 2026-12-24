#include "platforms/adapter.hpp"
#include <iostream>

int main(int argc, char** argv) {
    try {
        const auto args = rclcpp::init_and_remove_ros_arguments(argc, argv);
        tinynav::platforms::Options options;
        for (std::size_t i = 1; i < args.size(); ++i) {
            const auto& key = args[i];
            if (key == "--help") {
                std::cout << "tinynav_platform --platform simulator|lekiwi|unitree [--robot NAME]\n"
                             "  [--network-interface DEVICE] [--serial-port PORT] [--enable-motion]\n";
                rclcpp::shutdown();
                return 0;
            }
            if (key == "--enable-motion") {
                options.enable_motion = true;
                continue;
            }
            if (++i == args.size()) throw std::invalid_argument("Missing value for " + key);
            if (key == "--platform") options.platform = args[i];
            else if (key == "--robot") options.robot = args[i];
            else if (key == "--network-interface") options.network_interface = args[i];
            else if (key == "--serial-port") options.serial_port = args[i];
            else throw std::invalid_argument("Unknown option " + key);
        }
        rclcpp::spin(tinynav::platforms::create_adapter(options));
        rclcpp::shutdown();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "tinynav_platform: " << e.what() << '\n';
        if (rclcpp::ok()) rclcpp::shutdown();
        return 1;
    }
}
