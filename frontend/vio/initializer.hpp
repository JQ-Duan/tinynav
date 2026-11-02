#pragma once

#include "frontend/vio/vio_types.hpp"

#include <deque>

namespace tinynav::frontend {

enum class InitializationStatus { Ready, WaitingForData, MotionDetected, InvalidData };
enum class InitializationSampleStatus { Accepted, Duplicate, OutOfOrder, InvalidSample };

struct InitializationResult {
    InitializationStatus status{InitializationStatus::WaitingForData};
    std::optional<NavState> state;
    std::string detail;
};

// Feed all startup IMU samples, not just the two brackets of the first image.
// Requires the device to be stationary. Low sample variance alone cannot
// distinguish standstill from constant linear motion; the operator supplies
// this startup condition. Caller serializes add/initialize/reset.
class Initializer {
public:
    explicit Initializer(InitializerConfig config = {}, double gravity_mps2 = 9.81);
    ~Initializer();

    InitializationSampleStatus add(const PreparedImuSample& sample);
    InitializationResult initialize(TimestampNs frame_time_ns) const;
    std::size_t size() const;
    void reset();

private:
    const InitializerConfig config_;
    const double gravity_mps2_;
    std::deque<PreparedImuSample> samples_;
};

}  // namespace tinynav::frontend
