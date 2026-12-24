#include "frontend/sensors/sensor_receiver.hpp"

#include <exception>
#include <iostream>
#include <memory>

int main(int argc, char** argv) {
    try {
        rclcpp::init(argc, argv);
        auto receiver = std::make_shared<tinynav::frontend::SensorReceiver>();
        rclcpp::spin(receiver);
        rclcpp::shutdown();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "TinyNav failed: " << error.what() << '\n';
        if (rclcpp::ok()) {
            rclcpp::shutdown();
        }
        return 1;
    }
}
