#include "platforms/adapter.hpp"
#include "backend/ros_output.hpp"

#include <geometry_msgs/msg/twist.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>

namespace {
using namespace tinynav::platforms;
using namespace tinynav::backend;
using namespace std::chrono_literals;
using Twist = geometry_msgs::msg::Twist;
using Bool = std_msgs::msg::Bool;
using String = std_msgs::msg::String;

void test() {
    const std::string topic = "/tinynav_sim_test/velocity";
    Options options;
    for (const std::string platform : {"unitree","lekiwi","simulator"}) {
        options.platform = platform;
        auto dry = create_adapter(options);
        if (dry->count_publishers(topic) || dry->count_subscribers(topic))
            throw std::runtime_error("Unexpected dry run endpoint");
    }
    options.enable_motion = true;
    auto adapter = create_adapter(options);
    auto probe = std::make_shared<rclcpp::Node>("platform_test");
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(adapter);
    executor.add_node(probe);
    const auto sticky = rclcpp::QoS(1).transient_local();
    auto path = probe->create_publisher<Path>("/planning/trajectory_path",1);
    auto status = probe->create_publisher<String>("/tinynav/navigation_status",sticky);
    auto tracking = probe->create_publisher<Bool>("/tinynav/tracking",10);
    auto active = probe->create_publisher<Bool>("/nav/active",sticky);
    auto paused = probe->create_publisher<Bool>("/nav/paused",sticky);
    int commands{};
    double velocity{};
    auto receive = probe->create_subscription<Twist>(topic,10,[&](const Twist& m) {
        velocity = m.linear.x;
        ++commands;
    });
    Bool yes;
    yes.data = true;
    String state;
    state.data = R"({"ready":true,"state":"navigating"})";
    const cv::Matx33d R(0,0,1, -1,0,0, 0,-1,0);
    auto tick = [&](bool publish) {
        if (publish) {
            Header h;
            h.stamp = probe->now();
            tracking->publish(yes);
            path->publish(path_message({Pose(R,{0,0,0}),Pose(R,{0.2,0,0})},h));
        }
        executor.spin_some();
        std::this_thread::sleep_for(20ms);
    };
    for (int i = 0; i < 12; ++i) tick(true);
    if (commands) throw std::runtime_error("Manual preview armed simulation");
    active->publish(yes);
    status->publish(state);
    for (int i = 0; i < 100 && velocity == 0; ++i) tick(true);
    if (velocity != 0.2) throw std::runtime_error("No simulated velocity");
    for (int i = 0; i < 50 && velocity != 0; ++i) tick(false);
    if (velocity != 0) throw std::runtime_error("Simulation watchdog failed");
    for (int i = 0; i < 50 && velocity == 0; ++i) tick(true);
    paused->publish(yes);
    for (int i = 0; i < 12; ++i) tick(true);
    if (velocity != 0) throw std::runtime_error("Simulation pause failed");
}

}  // namespace

int main() {
    setenv("ROS_LOCALHOST_ONLY", "1", 1);
    setenv("ROS_DOMAIN_ID", "190", 1);
    const char* args[] = {"adapter_test","--ros-args","-r","/cmd_vel:=/tinynav_sim_test/velocity"};
    rclcpp::init(4,args);
    int result{};
    try { test(); }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        result = 1;
    }
    rclcpp::shutdown();
    return result;
}
