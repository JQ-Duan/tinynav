#pragma once

#include "maps/keyframe.hpp"

namespace tinynav::maps {

// Read a completed map. Only calibration, grids, vocabulary and ordered keys
// are held in memory. Fetch the large frame tensors by timestamp as needed.
struct NavigationMap {
    cv::Matx33d intrinsics;
    double baseline_m{};
    cv::Mat occupancy_grid;  // [x, y, z], uint8
    cv::Mat sdf_map;         // [x, y, z], float32
    cv::Vec3f origin;
    float resolution_m{};
    cv::Mat vlad_centres;
    std::vector<std::int64_t> stamps;
};

NavigationMap load_navigation_map(const MapStore& db);
cv::Mat read_vlad(const MapStore& db, const NavigationMap& map, std::int64_t stamp_ns);
Keyframe read_keyframe(const MapStore& db, const NavigationMap& map,
                       std::int64_t stamp_ns, std::uint64_t frame_id);

}  // namespace tinynav::maps
