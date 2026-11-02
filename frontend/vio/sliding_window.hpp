#pragma once

#include "frontend/vio/vio_types.hpp"

namespace tinynav::frontend {

// Owns retained keyframes and raw IMU edges. This first version uses bounded
// windows, not marginalization. Caller serializes access.
class SlidingWindow {
public:
    explicit SlidingWindow(std::size_t capacity = 5);
    ~SlidingWindow();
    SlidingWindow(const SlidingWindow&) = delete;
    SlidingWindow& operator=(const SlidingWindow&) = delete;

    // Creates a detached candidate snapshot, leaving the committed window
    // untouched. For later frames, IMU must cover latest keyframe -> current.
    WindowData propose(const WindowFrame& current,
                       const std::vector<PreparedImuSample>& interval_samples,
                       const std::optional<VisualLink>& link = std::nullopt) const;

    // Validate then deep-copy image/descriptor storage; failure changes nothing.
    void commit(const WindowData& window);
    // Borrowed views, invalidated by commit/reset. Do not mutate their cv::Mat
    // data through another alias; use propose() for an independent snapshot.
    const WindowData& data() const;
    const WindowFrame* latest() const;
    void reset();

private:
    const std::size_t capacity_;
    WindowData data_;
};

}  // namespace tinynav::frontend
