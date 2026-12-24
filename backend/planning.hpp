#pragma once

#include <opencv2/core/affine.hpp>
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace tinynav::backend {

using Pose = cv::Affine3d;
using Point = cv::Vec3d;
using Trajectory = std::vector<Pose>;

struct Robot {
    double length, width;
    Point camera_offset;  // Control centre to camera in optical frame (right, down, forward).
    double safety_radius, z_bottom, z_top;
    double min_linear{0.1}, max_linear{1.0}, min_angular{0.1}, max_angular{0.75};
};

Robot robot_specs(const std::string& name);

struct Speed {
    double linear{}, yaw{};
};

class LocalPlanner {
public:
    static constexpr double resolution = 0.05;
    static constexpr int extent = 100, layers = 10;

    explicit LocalPlanner(Robot robot);
    // False means no valid observations. A fresh path must not be issued.
    bool update(const cv::Mat& depth, const cv::Matx33d& K, const Pose& camera);
    Trajectory plan(const Pose& camera, const Point& target);
    std::array<Point, 4> footprint(const Pose& camera) const;
    const cv::Mat& obstacle_mask() const;
    const cv::Mat& distance_field() const;
    const cv::Mat& voxels() const;
    Point origin() const;

private:
    void roll(const Point& camera);
    void project_obstacles(double camera_z);
    double front_clearance(const Point& centre, Point forward) const;
    double collision_cost(const Trajectory& trajectory) const;

    Robot robot_;
    cv::Mat occupancy_, obstacles_, distances_;
    Point origin_{-2.5, -2.5, -0.25};
    Speed previous_;
    bool reverse_{};
};

class Controller {
public:
    explicit Controller(Robot robot);
    // Path spacing is one second (every tenth 0.1 s sample).
    void set_path(const Trajectory& path, double steady_seconds);
    Speed command(double steady_seconds);
    void stop();

private:
    Robot robot_;
    std::optional<double> path_time_, last_tick_;
    double period_{0.12};
    Speed desired_, previous_;
};

}  // namespace tinynav::backend
