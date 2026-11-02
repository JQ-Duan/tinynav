#pragma once

#include "frontend/vio/vio_types.hpp"

namespace tinynav::frontend {

enum class TrackBuildStatus { Ready, InvalidInput };

struct TrackBuildResult {
    TrackBuildStatus status{TrackBuildStatus::InvalidInput};
    std::vector<FeatureTrack> tracks;
    std::size_t rejected_matches{};
    std::string detail;
};

// Builds tracks from geometrically accepted matches. Feature IDs are local to
// their frames, with no fixed descriptor count/stride. Caller serializes use.
class TrackManager {
public:
    TrackManager();
    ~TrackManager();

    // Tracks contain at least two valid depth observations, at most one per
    // frame. Conflicting unions and unusable depth/masked points are rejected.
    TrackBuildResult build(const WindowData& window) const;
};

}  // namespace tinynav::frontend
