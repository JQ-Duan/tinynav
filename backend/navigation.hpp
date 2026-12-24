#pragma once

#include <rclcpp/rclcpp.hpp>
#include <memory>
#include <string>

namespace tinynav::backend {

struct Config {
    std::string robot{"pi_plus"};
    bool enable_motion{};
};

class Navigation final : public rclcpp::Node {
public:
    explicit Navigation(Config config);
    ~Navigation() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tinynav::backend
