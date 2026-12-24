#include "frontend/pipeline.hpp"
#include "frontend/sensors/stereo.hpp"

#include <opencv2/features2d.hpp>
#ifdef TINYNAV_TENSORRT
#include "infrastructure/inference/tensorrt_session.hpp"
#endif

#include <stdexcept>

namespace tinynav::frontend {

struct Pipeline::Vision {
    cv::Ptr<cv::ORB> orb;
    std::unique_ptr<infrastructure::InferenceSession> point_session, glue_session, stereo_session;
    std::unique_ptr<FeatureExtractor> extractor;
    std::unique_ptr<FeatureMatcher> matcher;
    std::unique_ptr<VisualFrontend> frontend;
    GeometryChecker geometry;

    explicit Vision(const PipelineConfig& config) {
        if (config.assembler.require_depth != config.retinify.empty())
            throw std::invalid_argument("Specify either registered depth or Retinify");
#ifndef TINYNAV_TENSORRT
        if (!config.retinify.empty()) throw std::invalid_argument("Retinify requires TensorRT");
#endif
        if (config.cpu_orb) {
            orb = cv::ORB::create(900, 1.2f, 8, 16, 0, 2, cv::ORB::HARRIS_SCORE, 31, 7);
            return;
        }
#ifdef TINYNAV_TENSORRT
        point_session = std::make_unique<infrastructure::TensorRtSession>(config.superpoint);
        glue_session = std::make_unique<infrastructure::TensorRtSession>(config.lightglue);
        extractor = std::make_unique<FeatureExtractor>(*point_session);
        matcher = std::make_unique<FeatureMatcher>(*glue_session);
        frontend = std::make_unique<VisualFrontend>(*extractor, *matcher);
#else
        throw std::invalid_argument("Build with TINYNAV_ENABLE_TENSORRT=ON or explicitly select ORB");
#endif
    }

    std::vector<FeatureMatch> match(const FeatureSet& a, const FeatureSet& b) {
        if (matcher) {
            auto result = matcher->match(a, b);
            if (result.status != FeatureStatus::Ready) throw std::runtime_error(result.detail);
            return std::move(result.matches);
        }
        if (a.descriptors.empty() || b.descriptors.empty()) return {};
        if (a.descriptors.cols != 32 || b.descriptors.cols != 32)
            throw std::invalid_argument("ORB requires a map with ORB descriptors");
        cv::Mat first, second;
        a.descriptors.convertTo(first, CV_8U);
        b.descriptors.convertTo(second, CV_8U);
        std::vector<cv::DMatch> raw;
        cv::BFMatcher(cv::NORM_HAMMING, true).match(first, second, raw);
        std::vector<FeatureMatch> out;
        for (auto m : raw) {
            if (m.distance <= 48 && a.valid.at(m.queryIdx) && b.valid.at(m.trainIdx))
                out.push_back({static_cast<std::size_t>(m.queryIdx), static_cast<std::size_t>(m.trainIdx),
                               1.f - m.distance / 256.f});
        }
        return out;
    }

    VisualResult process(const PreparedFrame& frame, const FeatureSet* ref) {
        if (frontend) return frontend->process(frame, ref);
        VisualResult result;
        auto& f = result.current_features.emplace();
        f.image_size = frame.left_gray.size();
        f.intrinsics = frame.calibration.left_intrinsics;
        f.frame_id = frame.id;
        f.timestamp_ns = frame.timestamp_ns;
        std::vector<cv::KeyPoint> points;
        cv::Mat descriptors;
        orb->detectAndCompute(frame.left_gray, frame.depth_valid_mask, points, descriptors);
        for (const auto& p : points) f.keypoints.push_back(p.pt);
        f.valid.assign(points.size(), 1);
        if (!descriptors.empty()) descriptors.convertTo(f.descriptors, CV_32F);
        result.status = VisualStatus::FeaturesOnly;
        if (!ref) return result;
        result.reference_frame_id = ref->frame_id;
        result.matches = match(*ref, f);
        result.geometry = geometry.check(*ref, f, result.matches,
                                         frame.depth_meters, frame.depth_valid_mask);
        result.status = result.geometry->status == GeometryStatus::Ready
            ? VisualStatus::Ready : VisualStatus::GeometryRejected;
        result.detail = result.geometry->detail;
        return result;
    }
};

Pipeline::Pipeline(PipelineConfig config)
    : config_(std::move(config)), frames_(history_, config_.assembler), preparer_(config_.depth),
      vision_(std::make_unique<Vision>(config_)), vio_(config_.vio),
      propagation_(config_.vio.gravity_mps2), imu_frame_(config_.vio.imu_frame_id) {
    if (config_.frame_period_ns < 0) throw std::invalid_argument("Invalid frame period");
}

Pipeline::~Pipeline() = default;

std::vector<FeatureMatch> Pipeline::match(const FeatureSet& ref, const FeatureSet& current) {
    return vision_->match(ref, current);
}

void Pipeline::calibration(const sensor_msgs::msg::CameraInfo& left,
                           const sensor_msgs::msg::CameraInfo& right) {
    if (preparer_.set_calibration(left, right) != PreparationStatus::Ready)
        throw std::invalid_argument("Invalid stereo projection matrices or baseline");
}

void Pipeline::emit_prediction() {
    auto value = propagation_.advance();
    if (value && odometry && (!config_.vio.max_speed_mps ||
        cv::norm(value->state.velocity_world_mps) <= *config_.vio.max_speed_mps)) odometry(*value);
}

bool Pipeline::imu(const ImuSamplePtr& msg) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!msg || msg->header.frame_id.empty() ||
        (!imu_frame_.empty() && imu_frame_ != msg->header.frame_id)) return false;
    const auto status = history_.push(msg);
    if (status != ImuPushStatus::Accepted && status != ImuPushStatus::AcceptedWithEviction)
        return false;
    imu_frame_ = msg->header.frame_id;
    const auto& a = msg->linear_acceleration;
    const auto& w = msg->angular_velocity;
    PreparedImuSample sample{sensor_timestamp_ns(msg->header.stamp), {a.x,a.y,a.z}, {w.x,w.y,w.z}};
    if (!initialized_) {
        startup_.push_back(sample);
        if (startup_.size() > config_.vio.initializer.max_samples) startup_.pop_front();
    }
    propagation_.observe(sample);
    emit_prediction();
    return true;
}

FrameAssembler& Pipeline::images() { return frames_; }
const Counters& Pipeline::counters() const { return counters_; }

void Pipeline::process(const SynchronizedFrame& synced) {
    ++counters_.images;
    if (last_attempt_ && synced.timestamp_ns - *last_attempt_ < config_.frame_period_ns) {
        frames_.discard_frame(synced.id);
        ++counters_.skipped;
        return;
    }
    auto prepared = requires_depth() ? preparer_.prepare(synced) : preparer_.prepare_stereo(synced);
    if (!prepared.frame) {
        frames_.discard_frame(synced.id);
        counters_.last_error = prepared.detail;
        ++counters_.rejected;
        if (tracking_lost) tracking_lost(prepared.detail);
        return;
    }
    last_attempt_ = synced.timestamp_ns;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        while (!startup_.empty() && startup_.front().timestamp_ns <= synced.timestamp_ns) {
            vio_.add_imu(startup_.front());
            startup_.pop_front();
        }
    }
    auto& frame = *prepared.frame;
#ifdef TINYNAV_TENSORRT
    if (!requires_depth()) {
        if (!vision_->stereo_session) {
            const auto size = retinify_size(frame.left_gray.size());
            std::vector<std::int64_t> dims{1,size.height,size.width,1};
            vision_->stereo_session = std::make_unique<infrastructure::TensorRtSession>(
                config_.retinify, std::vector<infrastructure::TensorSpec>{{"left",dims},{"right",dims}});
        }
        retinify_depth(*vision_->stereo_session, frame);
    }
#endif
    auto visual = vision_->process(frame, vio_.reference_features());
    if (visual.status == VisualStatus::ExtractionFailed || visual.status == VisualStatus::MatchingFailed)
        throw std::runtime_error("Visual model failed: " + visual.detail);
    const auto estimate = vio_.process(frame, visual);
    if (!estimate.accepted) {
        frames_.discard_frame(synced.id);
        if (estimate.status == VioStatus::WaitingForInitialization) ++counters_.waiting;
        else ++counters_.rejected;
        counters_.last_error = estimate.detail;
        if (tracking_lost) tracking_lost(estimate.detail);
        return;
    }
    if (!frames_.commit_frame(synced.id)) throw std::logic_error("Frame no longer pending");
    if (estimate.status == VioStatus::ImuOnly) {
        if (!estimate.publishable) {
            ++counters_.rejected;
            counters_.last_error = estimate.detail;
            if (tracking_lost) tracking_lost(estimate.detail);
            return;
        }
        ++counters_.degraded;
        counters_.last_error = estimate.detail;
    } else {
        ++counters_.tracking;
    }
    if (estimate.keyframe_selected) ++counters_.keyframes;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        initialized_ = true;
        startup_.clear();
        if (!propagation_.correct(*estimate.state))
            throw std::runtime_error("VIO correction outside continuous IMU history");
        emit_prediction();
    }
    if (frame_ready) frame_ready({frame, visual, estimate});
}

void Pipeline::drain() {
    for (;;) {
        auto r = frames_.peek_frame();
        switch (r.status) {
        case FrameAssemblyStatus::WaitingForImages:
        case FrameAssemblyStatus::WaitingForImu: return;
        case FrameAssemblyStatus::ImuHistoryUnavailable:
            // A camera stream can start before the very first IMU. Never
            // re-anchor a running trajectory across a gap in its history.
            if (!vio_.latest_state()) {
                frames_.reset();
                ++counters_.skipped;
                return;
            }
            throw std::runtime_error("IMU history lost; restart trajectory");
        case FrameAssemblyStatus::Ready:
            process(*r.frame);
            break;
        default: throw std::runtime_error("Invalid image/IMU timeline");
        }
    }
}

}  // namespace tinynav::frontend
