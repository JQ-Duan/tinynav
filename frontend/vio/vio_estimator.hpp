#pragma once

#include "frontend/features/visual_frontend.hpp"
#include "frontend/vio/initializer.hpp"
#include "frontend/vio/imu_preintegrator.hpp"
#include "frontend/vio/keyframe_selector.hpp"
#include "frontend/vio/sliding_window.hpp"
#include "frontend/vio/track_manager.hpp"
#include "frontend/vio/window_optimizer.hpp"

namespace tinynav::frontend {

// Owns VIO history, not sensor subscriptions or threads. Serialize every method
// on the frontend worker; a sensor callback should queue data for that worker.
class VioEstimator {
public:
    explicit VioEstimator(VioConfig config);
    ~VioEstimator();

    // Feed every startup IMU, including before the first image. PreparedFrame
    // alone may contain only two first-image brackets, insufficient to start.
    InitializationSampleStatus add_imu(const PreparedImuSample& sample);

    // Pass reference_features() to VisualFrontend before calling process().
    // Only result.accepted authorizes advancing the assembler's time anchor.
    // Initialized/Tracking are visual states; ImuOnly is explicitly degraded.
    // On rejected input, retained window and consumed timestamp are unchanged.
    VioResult process(const PreparedFrame& frame, const VisualResult& visual);

    // Pointer remains valid until process/reset; caller must not retain it past
    // either call. It represents the most recent retained keyframe.
    const FeatureSet* reference_features() const;
    const WindowData& window() const;
    std::optional<NavState> latest_state() const;
    void reset();

private:
    const VioConfig config_;
    Initializer initializer_;
    ImuPreintegrator preintegrator_;
    TrackManager tracks_;
    SlidingWindow window_;
    WindowOptimizer optimizer_;
    KeyframeSelector keyframes_;
    std::optional<NavState> latest_state_;
    std::vector<PreparedImuSample> pending_imu_;
    std::string imu_frame_id_;
    std::size_t consecutive_losses_{};
    std::optional<NavState> last_visual_;
};

}  // namespace tinynav::frontend
