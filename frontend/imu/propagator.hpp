#pragma once

#include "frontend/sensors/data_preparer.hpp"
#include "types/nav_state.hpp"

#include <deque>

namespace tinynav::frontend {

struct Prediction {
    NavState state;
    cv::Vec3d angular_velocity_radps;
};

// Feed monotonically ordered raw IMUs and (possibly delayed) visual states.
// Single owner. Corrections replace the integration origin, never the log.
class Propagator {
public:
    explicit Propagator(double gravity_mps2 = 9.81, TimestampNs period_ns = 50'000'000,
                        std::size_t capacity = 2000);
    bool observe(const PreparedImuSample& sample);
    bool correct(const NavState& anchor);
    std::optional<Prediction> advance();
    void reset();

private:
    double gravity_;
    TimestampNs period_;
    std::size_t capacity_;
    std::deque<PreparedImuSample> history_;
    std::optional<NavState> state_;
    std::optional<TimestampNs> anchor_, published_, evicted_;
};

}  // namespace tinynav::frontend
