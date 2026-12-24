#include "frontend/imu/propagator.hpp"

#include <opencv2/calib3d.hpp>

#include <cmath>
#include <stdexcept>

namespace tinynav::frontend {
namespace {
bool valid(const NavState& s) {
    if (!cv::checkRange(s.T_world_imu) || !cv::checkRange(s.velocity_world_mps) ||
        !cv::checkRange(s.bias.accelerometer_mps2) || !cv::checkRange(s.bias.gyroscope_radps))
        return false;
    const auto R = s.T_world_imu.get_minor<3, 3>(0, 0);
    return cv::norm(R.t() * R - cv::Matx33d::eye()) < 1e-5 && cv::determinant(R) > 0 &&
           cv::norm(s.T_world_imu.row(3) - cv::Matx14d(0, 0, 0, 1)) < 1e-8;
}
}  // namespace

Propagator::Propagator(double gravity, TimestampNs period, std::size_t capacity)
    : gravity_(gravity), period_(period), capacity_(capacity) {
    if (!std::isfinite(gravity) || gravity <= 0 || period < 0 || !capacity)
        throw std::invalid_argument("Invalid IMU propagation configuration");
}

void Propagator::reset() {
    state_.reset();
    history_.clear();
    anchor_.reset();
    published_.reset();
    evicted_.reset();
}

bool Propagator::observe(const PreparedImuSample& sample) {
    if (!history_.empty() && sample.timestamp_ns <= history_.back().timestamp_ns) return false;
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(sample.acceleration_mps2[i]) ||
            !std::isfinite(sample.angular_velocity_radps[i])) return false;
    history_.push_back(sample);
    if (history_.size() > capacity_) {
        evicted_ = history_.front().timestamp_ns;
        history_.pop_front();
    }
    return true;
}

bool Propagator::correct(const NavState& anchor) {
    if (!valid(anchor) || (anchor_ && anchor.timestamp_ns <= *anchor_) ||
        (evicted_ && anchor.timestamp_ns < *evicted_)) return false;
    state_ = anchor;
    anchor_ = anchor.timestamp_ns;
    return true;
}

std::optional<Prediction> Propagator::advance() {
    if (!state_ || history_.empty() || (evicted_ && state_->timestamp_ns < *evicted_)) return {};
    const auto end = history_.back().timestamp_ns;
    const auto last = std::max(state_->timestamp_ns, published_.value_or(state_->timestamp_ns));
    if (end <= last || static_cast<long double>(end) - last < period_) return {};

    Prediction result{*state_, {}};
    auto& s = result.state;
    auto R = s.T_world_imu.get_minor<3, 3>(0, 0);
    cv::Vec3d p(s.T_world_imu(0, 3), s.T_world_imu(1, 3), s.T_world_imu(2, 3));
    for (const auto& m : history_) {
        if (m.timestamp_ns <= s.timestamp_ns) continue;
        const double dt = (static_cast<long double>(m.timestamp_ns) - s.timestamp_ns) * 1e-9L;
        const auto acc = cv::Vec3d(m.acceleration_mps2.data()) - s.bias.accelerometer_mps2;
        result.angular_velocity_radps = cv::Vec3d(m.angular_velocity_radps.data()) - s.bias.gyroscope_radps;
        const auto a = R * acc - cv::Vec3d(0, 0, gravity_);
        p += s.velocity_world_mps * dt + 0.5 * a * dt * dt;
        s.velocity_world_mps += a * dt;
        cv::Matx33d dR;
        cv::Rodrigues(result.angular_velocity_radps * dt, dR);
        R = R * dR;
        s.timestamp_ns = m.timestamp_ns;
    }
    for (int i = 0; i < 3; ++i) {
        s.T_world_imu(i, 3) = p[i];
        for (int j = 0; j < 3; ++j) s.T_world_imu(i, j) = R(i, j);
    }
    if (!valid(s)) return {};
    state_ = s;
    published_ = end;
    return result;
}

}  // namespace tinynav::frontend
