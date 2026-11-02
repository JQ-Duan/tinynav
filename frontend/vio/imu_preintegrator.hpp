#pragma once

#include "frontend/vio/vio_types.hpp"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace gtsam {
class PreintegratedCombinedMeasurements;
}

namespace tinynav::frontend {

enum class ImuIntegrationStatus { Ready, InvalidInput, MissingCoverage, GapTooLarge };

struct PreintegrationResult {
    ImuIntegrationStatus status{ImuIntegrationStatus::InvalidInput};
    std::shared_ptr<gtsam::PreintegratedCombinedMeasurements> measurement;
    TimestampNs start_ns{};
    TimestampNs end_ns{};
    std::size_t integrated_samples{};
    std::string detail;
};

// Stateless integration of raw IMU samples in their measurement frame. GTSAM
// applies the bias exactly once; gravity is world -Z. Camera extrinsics belong
// to visual factors, not this IMU-to-IMU preintegration.
class ImuPreintegrator {
public:
    explicit ImuPreintegrator(ImuNoiseConfig noise = {}, double gravity_mps2 = 9.81,
                             std::optional<TimestampNs> max_gap_ns = std::nullopt);
    ~ImuPreintegrator();

    // Requires ordered samples bracketing [start,end]. Each interval uses its
    // right endpoint sample, including the first sample after end for a tail,
    // matching the original integrate_until rule. Inputs remain unchanged.
    // Zero duration is valid with coverage and contributes no integration.
    PreintegrationResult integrate(const std::vector<PreparedImuSample>& samples,
                                   TimestampNs start, TimestampNs end,
                                   const ImuBias& bias) const;

    // Predicts at result.end_ns, retaining the source frame ID for the caller
    // to replace. Throws invalid_argument for invalid state/result or mismatch.
    NavState predict(const NavState& state, const PreintegrationResult& result) const;

private:
    const ImuNoiseConfig noise_;
    const double gravity_mps2_;
    const std::optional<TimestampNs> max_gap_ns_;
};

}  // namespace tinynav::frontend
