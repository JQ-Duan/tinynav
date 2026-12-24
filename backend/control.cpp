#include "backend/planning.hpp"

#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tinynav::backend {

Robot robot_specs(const std::string& name) {
    if (name == "go2" || name == "go2w")
        return {0.4, 0.3, {0, 0, 0.2}, 0.2, -0.4, 0.4};
    if (name == "b2" || name == "b2w")
        return {1.1, 0.5, {0, 0, 0.3}, 0.1, -0.6, 0.6};
    if (name == "g1")
        return {0.3, 0.5, {0, 0, 0.1}, 0.15, -0.8, 0.6, 0.2, 1, 0.3, 0.75};
    if (name == "pi_plus")
        return {0.34, 0.34, {-0.0050852303, -0.3413720131, 0.0629250035},
                0.12, -0.34, 0.4, 0.1, 0.3, 0.1, 0.6};
    throw std::invalid_argument("Unsupported robot: " + name);
}

Controller::Controller(Robot robot) : robot_(robot) {}

void Controller::stop() {
    desired_ = previous_ = {};
    path_time_.reset();
    last_tick_.reset();
    period_ = 0.12;
}

void Controller::set_path(const Trajectory& path, double now) {
    if (path.size() < 2 || !cv::checkRange(path[0].matrix) || !cv::checkRange(path[1].matrix)) {
        stop();
        return;
    }
    // Optical coordinates to conventional body axes, +X forward and +Y left.
    static const cv::Matx33d optical_body(0,-1,0, 0,0,-1, 1,0,0);
    const auto R = path[0].rotation() * optical_body;
    const auto p = R.t() * (path[1].translation() - path[0].translation());
    Point rotvec;
    cv::Rodrigues(R.t() * path[1].rotation() * optical_body, rotvec);
    const double heading = std::atan2(p[1], p[0]);
    double yaw = rotvec[2];
    double forward = std::clamp(p[0], 0.0, robot_.max_linear);
    if (p[0] < -1e-8) {
        forward = -std::min(0.3, robot_.max_linear);
        yaw = 0;
    } else if (std::hypot(p[0], p[1]) > 1e-8 && std::abs(heading) > 80.0 * CV_PI / 180.0) {
        forward = 0;
        yaw = heading;
    } else if (forward > 1e-8 && std::abs(heading) > 0.45) {
        forward = 0;
        yaw = std::clamp(1.6 * heading, -0.6, 0.6);
    }
    desired_ = {forward, std::clamp(yaw, -robot_.max_angular, robot_.max_angular)};
    if (path_time_) period_ = 0.85 * period_ + 0.15 * std::clamp(now - *path_time_, 0.05, 0.5);
    path_time_ = now;
}

Speed Controller::command(double now) {
    if (!path_time_) return {};
    const double age = now - *path_time_;
    if (age < 0 || age > std::max(0.8, 5.0 * period_)) {
        stop();
        return {};
    }
    Speed out = desired_;
    if (age > std::max(0.35, 3.5 * period_)) {
        out.linear *= 0.3;
        out.yaw *= 0.5;
    }
    const double dt = std::clamp(now - last_tick_.value_or(now - 1.0/12.0), 0.001, 0.2);
    last_tick_ = now;
    if (out.linear >= 0) {
        const double previous = std::max(0.0, previous_.linear);
        const double linear = previous + std::clamp(out.linear - previous, -0.6 * dt, 0.6 * dt);
        if (linear < robot_.min_linear)
            out.linear = out.linear >= robot_.min_linear ? robot_.min_linear : 0;
        else out.linear = linear;
        if (std::abs(out.yaw) < robot_.min_angular) out.yaw = 0;
    }
    previous_ = out;
    return out;
}

}  // namespace tinynav::backend
