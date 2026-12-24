#include "frontend/imu/propagator.hpp"

#include <cmath>
#include <stdexcept>

using namespace tinynav;
using namespace tinynav::frontend;
static void check(bool ok) { if (!ok) throw std::runtime_error("IMU propagation regression"); }

int main() {
    Propagator p;
    NavState a;
    a.bias.accelerometer_mps2 = {0.1, 0, 0};
    a.bias.gyroscope_radps = {0, 0, 0.2};
    PreparedImuSample m{0, {1.1, 0, 9.81}, {0, 0, 0.2}};
    check(p.observe(m) && !p.observe(m) && !p.advance() && p.correct(a));
    m.timestamp_ns = 49'000'000;
    check(p.observe(m) && !p.advance());
    m.timestamp_ns = 50'000'000;
    check(p.observe(m));
    auto r = p.advance();
    check(r && std::abs(r->state.T_world_imu(0, 3) - 0.00125) < 1e-12);
    check(cv::norm(r->state.velocity_world_mps - cv::Vec3d(0.05, 0, 0)) < 1e-12);
    a.timestamp_ns = 25'000'000;
    a.T_world_imu(0, 3) = 1.0;
    check(p.correct(a) && !p.advance() && !p.correct(a));
    m.timestamp_ns = 100'000'000;
    m.angular_velocity_radps[2] = 1.2;
    check(p.observe(m));
    r = p.advance();
    check(r && std::abs(r->state.T_world_imu(0, 3) - 1.0028125) < 1e-12);
    check(std::abs(r->state.T_world_imu(1, 0) - std::sin(0.05)) < 1e-12);
    check(!p.advance());
    p.reset();
    check(!p.advance());
    Propagator small(9.81, 0, 1);
    check(small.observe(m));
    m.timestamp_ns++;
    check(small.observe(m) && !small.correct(a));
    a.timestamp_ns = m.timestamp_ns;
    check(small.correct(a));
    m.acceleration_mps2[1] = NAN;
    ++m.timestamp_ns;
    check(!small.observe(m));
}
