#pragma once

#include "backend/planning.hpp"
#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

namespace tinynav::backend {

using Header = std_msgs::msg::Header;
using Odom = nav_msgs::msg::Odometry;
using Path = nav_msgs::msg::Path;
using Image = sensor_msgs::msg::Image;
using Grid = nav_msgs::msg::OccupancyGrid;

Pose decode_pose(const Odom& odom);
Odom odometry(const Pose& pose, const Header& header, const std::string& child);
Path path_message(const Trajectory& poses, const Header& header);

class Visualization {
public:
    explicit Visualization(rclcpp::Node& node);
    void publish_grid(const LocalPlanner& planner, const Pose& camera, const Header& header);
    void publish_transform(const Pose& world_from_map, const Header& header);

private:
    rclcpp::Publisher<Grid>::SharedPtr obstacles_, occupancy_;
    rclcpp::Publisher<Image>::SharedPtr height_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud>::SharedPtr footprint_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr voxels_, esdf_;
    rclcpp::Publisher<tf2_msgs::msg::TFMessage>::SharedPtr tf_;
};

}  // namespace tinynav::backend
