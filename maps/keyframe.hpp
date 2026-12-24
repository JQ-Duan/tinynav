#pragma once

#include "frontend/features/feature_types.hpp"
#include "maps/map_store.hpp"

#include <optional>

namespace tinynav::maps {

// Local feature slots (including padding) retain the indices used for matching.
// TensorRT scores are optional because the C++ frontend returns only a mask.
struct Keyframe {
    cv::Matx44d T_map_camera{cv::Matx44d::eye()};
    cv::Mat depth_meters;
    frontend::FeatureSet features;
    std::optional<std::vector<float>> scores;
};

// Store these fields under Scope::Frame at features.timestamp_ns. The database
// key supplies the timestamp on read. Frame IDs are local to the active session.
Fields encode_keyframe(const Keyframe& frame);
Keyframe decode_keyframe(const Fields& fields, std::int64_t stamp_ns,
                         std::uint64_t frame_id, const cv::Matx33d& intrinsics);

}  // namespace tinynav::maps
