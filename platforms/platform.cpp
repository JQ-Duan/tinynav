#include "platforms/platform.hpp"

#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tinynav::platforms {

bool Velocity::moving() const { return x != 0 || y != 0 || yaw != 0; }

Velocity limited(Velocity v, const backend::Robot& robot) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.yaw)) return {};
    const double scale = robot.max_linear / std::max(robot.max_linear, std::hypot(v.x, v.y));
    return {v.x * scale, v.y * scale, std::clamp(v.yaw, -robot.max_angular, robot.max_angular)};
}

Velocity trajectory_velocity(const backend::Trajectory& path, double age,
                             const backend::Robot& robot) {
    if (path.size() < 2 || !(age >= -0.1 && age <= 0.4)) return {};
    const auto& start = path[0];
    const auto& next = path[1];
    if (!cv::checkRange(start.matrix) || !cv::checkRange(next.matrix)) return {};
    // The planner publishes every tenth 100 ms sample. Both platform
    // controllers consume that same one-second interval in optical axes.
    const auto from_world = start.rotation().t();
    const auto delta = from_world * (next.translation() - start.translation());
    cv::Vec3d rotation;
    cv::Rodrigues(from_world * next.rotation(), rotation);
    return limited({delta[2], 0, -rotation[1]}, robot);
}

std::array<int,3> wheel_speeds(Velocity cmd) {
    // LeKiwi STS3215 left, rear, right. Keep yaw in rad/s throughout,
    // and scale all three wheels together to preserve steering.
    if (!std::isfinite(cmd.x) || !std::isfinite(cmd.y) || !std::isfinite(cmd.yaw)) return {};
    const auto turn = 0.125 * cmd.yaw;
    const auto forward = std::sqrt(3.) * cmd.x / 2;
    std::array<double,3> wheel{-forward + cmd.y/2 + turn, -cmd.y + turn,
                                forward + cmd.y/2 + turn};
    double factor = 4096 / (2 * CV_PI * 0.05);
    for (double speed : wheel) {
        if (!std::isfinite(speed)) return {};
        if (speed != 0) factor = std::min(factor, 3000 / std::abs(speed));
    }
    std::array<int,3> ticks{};
    for (std::size_t i = 0; i < ticks.size(); ++i)
        ticks[i] = static_cast<int>(std::nearbyint(wheel[i] * factor));
    return ticks;
}

void Drive::posture(bool) { throw std::logic_error("This platform has no posture control"); }
std::optional<int> Drive::battery() const { return std::nullopt; }

}  // namespace tinynav::platforms
