#include "web/server.hpp"
#include "maps/map_store.hpp"

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/string.hpp>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <poll.h>
#include <thread>

namespace fs = std::filesystem;
using namespace std::chrono_literals;

void make_map(const fs::path& dir) {
    using namespace tinynav::maps;
    if (!fs::create_directories(dir)) throw std::runtime_error("Expected a new map directory");
    float origin[]{0, 0, 0, 1}, distances[12];
    std::fill_n(distances, 12, 2.f);
    distances[7] = .01f;
    Array meta{"<f4", {4}, std::vector<std::uint8_t>(sizeof(origin))};
    Array sdf{"<f4", {3, 2, 2}, std::vector<std::uint8_t>(sizeof(distances))};
    std::memcpy(meta.data.data(), origin, sizeof(origin));
    std::memcpy(sdf.data.data(), distances, sizeof(distances));
    MapStore db(dir / "map.sqlite3", OpenMode::Create);
    db.write(Scope::Map, 0, {{"occupancy_meta", meta}, {"sdf_map", sdf},
        {"occupancy_grid", {"|u1", {3, 2, 2}, {2,0,0,0,1,1,1,0,0,2,0,0}}}});
}

void fixture(const fs::path& root) {
    auto original = root / "maps/test";
    make_map(original);
    fs::create_directories(root / "site");
    std::ofstream(root / "site/index.html") << "TinyNav";
    tinynav::web::Config config;
    config.root = root;
    config.site = root / "site";
    config.port = 0;
    config.build = [](const std::string& bag, const std::string& output) {
        if (!fs::is_regular_file(fs::path(bag) / "metadata.yaml"))
            throw std::runtime_error("Incomplete bag");
        std::this_thread::sleep_for(300ms);
        if (fs::exists(fs::path(bag) / "simulate_failure"))
            throw std::runtime_error("Simulated failure");
        make_map(output);
    };

    rclcpp::Node node("tinynav_web_test_source");
    using Image = sensor_msgs::msg::Image;
    using Imu = sensor_msgs::msg::Imu;
    using String = std_msgs::msg::String;
    using Odom = nav_msgs::msg::Odometry;
    using Mask = nav_msgs::msg::OccupancyGrid;
    auto imu = node.create_publisher<Imu>("/camera/camera/imu", 32);
    auto image = node.create_publisher<Image>("/camera/camera/infra1/image_rect_raw", 5);
    auto odometry = node.create_publisher<Odom>("/slam/odometry_visual", 5);
    auto mask = node.create_publisher<Mask>("/planning/obstacle_mask", 5);
    auto height = node.create_publisher<Image>("/planning/height_map", 5);
    auto progress = node.create_publisher<String>("/mapping/nav_progress", 5);
    auto status = node.create_publisher<String>("/tinynav/navigation_status", rclcpp::QoS(1).transient_local());

    tinynav::web::Server server(config);
    std::cout << "PORT " << server.port() << std::endl;
    pollfd quit{0, POLLIN, 0};
    for (int tick = 0; rclcpp::ok() && ::poll(&quit, 1, 3) == 0; ++tick) {
        Imu sample;
        sample.header.stamp = rclcpp::Time(1000000000LL + tick * 4000000LL);
        imu->publish(sample);
        if (tick % 15) continue;
        Image frame;
        frame.width = frame.step = 32;
        frame.height = 24;
        frame.encoding = "mono8";
        frame.data.assign(32 * 24, 127);
        frame.header = sample.header;
        image->publish(frame);
        height->publish(frame);
        Mask grid;
        grid.info.width = 3;
        grid.info.height = 2;
        grid.info.resolution = .2f;
        grid.data = {0,0,100,0,100,0};
        mask->publish(grid);
        Odom pose;
        pose.header = sample.header;
        pose.pose.pose.position.x = .5;
        odometry->publish(pose);
        String text;
        text.data = R"({"current_index":0,"total":2})";
        progress->publish(text);
        text.data = R"({"ready":true,"map_path":")" + original.string() + R"("})";
        status->publish(text);
    }
}

int main(int argc, char** argv) {
    if (argc != 2 || !std::getenv("ROS_LOCALHOST_ONLY") || !std::getenv("ROS_DOMAIN_ID") ||
        std::string(std::getenv("ROS_LOCALHOST_ONLY")) != "1" ||
        std::string(std::getenv("ROS_DOMAIN_ID")) != "196") return 2;
    rclcpp::init(argc, argv);
    fixture(fs::canonical(argv[1]));
    rclcpp::shutdown();
}
