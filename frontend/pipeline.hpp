#pragma once

#include "frontend/imu/propagator.hpp"
#include "frontend/vio/vio_estimator.hpp"

#include <functional>
#include <mutex>

namespace tinynav::frontend {

struct PipelineConfig {
    VioConfig vio;
    DataPreparerConfig depth;
    FrameAssemblerConfig assembler;
    TimestampNs frame_period_ns{250'000'000};
    bool cpu_orb{};
    std::string retinify;
    std::string superpoint;
    std::string lightglue;
};

struct Counters {
    std::size_t images{}, skipped{}, waiting{}, rejected{}, tracking{}, degraded{}, keyframes{};
    std::string last_error;
};

struct Output {
    // Valid for the duration of the callback.
    const PreparedFrame& frame;
    const VisualResult& visual;
    const VioResult& estimate;
};

class Pipeline {
public:
    explicit Pipeline(PipelineConfig config);
    ~Pipeline();
    // IMU ingestion can run independently of the serial vision worker.
    bool imu(const ImuSamplePtr& sample);
    // All other methods must run on a single worker.
    void calibration(const sensor_msgs::msg::CameraInfo& left,
                     const sensor_msgs::msg::CameraInfo& right);
    FrameAssembler& images();
    bool requires_depth() const { return config_.assembler.require_depth; }
    void drain();
    std::vector<FeatureMatch> match(const FeatureSet& reference, const FeatureSet& current);
    const Counters& counters() const;
    // Called on the vision worker for accepted frames (including IMU-only).
    std::function<void(const Output&)> frame_ready;
    // Called under the propagation lock. No re-entry into Pipeline.
    std::function<void(const Prediction&)> odometry;
    std::function<void(const std::string&)> tracking_lost;

private:
    struct Vision;
    void emit_prediction();
    void process(const SynchronizedFrame& frame);
    PipelineConfig config_;
    ImuBuffer history_;
    FrameAssembler frames_;
    DataPreparer preparer_;
    std::unique_ptr<Vision> vision_;
    VioEstimator vio_;
    std::mutex mutex_;
    Propagator propagation_;
    std::deque<PreparedImuSample> startup_;
    std::string imu_frame_;
    bool initialized_{};
    std::optional<TimestampNs> last_attempt_;
    Counters counters_;
};

}  // namespace tinynav::frontend
