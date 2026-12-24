#pragma once

#include "platforms/platform.hpp"
#include <rclcpp/rclcpp.hpp>

namespace tinynav::platforms {

struct Options {
    std::string platform{"simulator"};
    std::string robot{"pi_plus"};
    std::string network_interface;
    std::string serial_port;
    bool enable_motion{};
};

std::shared_ptr<rclcpp::Node> create_adapter(const Options& options);

}  // namespace tinynav::platforms
