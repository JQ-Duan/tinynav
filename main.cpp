#ifdef TINYNAV_RUNTIME
#include "runtime/application.hpp"
#endif
#include "frontend/sensors/sensor_receiver.hpp"

#include <exception>
#include <iostream>
#include <memory>

int main(int argc, char** argv) {
    try {
#ifdef TINYNAV_RUNTIME
        return tinynav::runtime::run(rclcpp::remove_ros_arguments(argc,argv),argc,argv);
#else
        rclcpp::init(argc, argv);
        auto receiver = std::make_shared<tinynav::frontend::SensorReceiver>();
        rclcpp::spin(receiver);
        rclcpp::shutdown();
        return 0;
#endif
    } catch (const std::exception& error) {
        std::cerr << "TinyNav failed: " << error.what() << '\n';
        if (rclcpp::ok()) {
            rclcpp::shutdown();
        }
        return 1;
    }
}
