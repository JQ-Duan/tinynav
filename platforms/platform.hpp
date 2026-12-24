#pragma once

#include "backend/planning.hpp"
#include <array>
#include <memory>
#include <optional>
#include <string>

namespace tinynav::platforms {

struct Velocity {
    double x{}, y{}, yaw{};
    bool moving() const;
};

Velocity limited(Velocity v, const backend::Robot& limits);
Velocity trajectory_velocity(const backend::Trajectory& path, double age_s,
                             const backend::Robot& limits);
std::array<int,3> wheel_speeds(Velocity command);

class Drive {
public:
    virtual ~Drive() = default;
    virtual void velocity(Velocity command) = 0;
    virtual void posture(bool stand);
    virtual std::optional<int> battery() const;
};

std::unique_ptr<Drive> connect_unitree(const std::string& model, const std::string& interface);
std::unique_ptr<Drive> connect_lekiwi(const std::string& port);

}  // namespace tinynav::platforms
