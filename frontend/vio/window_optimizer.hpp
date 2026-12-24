#pragma once

#include "frontend/vio/vio_types.hpp"

namespace tinynav::frontend {

// Rebuild a bounded GTSAM graph for each call. State poses are world-from-IMU;
// visual factors use the explicit IMU-from-camera extrinsic. PnP is an initial
// guess, not an additional pose factor duplicating the same visual evidence.
// Sliding out old frames uses new first-frame priors, not full marginalization.
class WindowOptimizer {
public:
    explicit WindowOptimizer(const VioConfig& config);
    ~WindowOptimizer();

    // Does not modify the window. Failure returns no replacement states.
    OptimizationResult optimize(const WindowData& window,
                                const std::vector<FeatureTrack>& tracks) const;

private:
    const VioConfig config_;
};

}  // namespace tinynav::frontend
