#pragma once

#include "camera.hpp"
#include <rclcpp/rclcpp.hpp>

namespace tinynav::zed {

class Bridge : public rclcpp::Node {
public:
    Bridge(std::unique_ptr<Camera> camera, const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    ~Bridge() override;
    void start();
    bool running() const;
    void finish();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tinynav::zed
