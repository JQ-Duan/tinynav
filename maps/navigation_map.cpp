#include "maps/navigation_map.hpp"

#include <cmath>
#include <stdexcept>

namespace tinynav::maps {
namespace {

cv::Mat load(const Fields& fields, const char* name, const char* dtype, std::size_t rank) {
    const auto& a = fields.at(name);
    if (a.dtype != dtype || a.shape.size() != rank || a.data.empty())
        throw std::invalid_argument(std::string("Invalid map field: ") + name);
    return a.to_mat();
}

}  // namespace

NavigationMap load_navigation_map(const MapStore& db) {
    const auto fields = db.read(Scope::Map, 0, {"intrinsics", "baseline", "occupancy_grid",
                                               "occupancy_meta", "sdf_map", "vlad_centres"});
    NavigationMap map;
    const auto k = load(fields, "intrinsics", "<f8", 2);
    map.baseline_m = load(fields, "baseline", "<f8", 0).at<double>(0);
    if (k.size() != cv::Size(3, 3) || !cv::checkRange(k) ||
        k.at<double>(0, 0) <= 0 || k.at<double>(1, 1) <= 0 ||
        !std::isfinite(map.baseline_m) || map.baseline_m <= 0)
        throw std::invalid_argument("Invalid map calibration");
    k.copyTo(map.intrinsics);
    map.occupancy_grid = load(fields, "occupancy_grid", "|u1", 3);
    map.sdf_map = load(fields, "sdf_map", "<f4", 3);
    const auto grid = load(fields, "occupancy_meta", "<f4", 1);
    if (map.occupancy_grid.size != map.sdf_map.size || grid.total() != 4 ||
        !cv::checkRange(grid) || grid.at<float>(3) <= 0)
        throw std::invalid_argument("Inconsistent map grid or resolution");
    map.origin = {grid.at<float>(0), grid.at<float>(1), grid.at<float>(2)};
    map.resolution_m = grid.at<float>(3);
    map.vlad_centres = load(fields, "vlad_centres", "<f4", 2);
    if (!cv::checkRange(map.vlad_centres)) throw std::invalid_argument("Invalid VLAD vocabulary");

    map.stamps = db.stamps(Scope::Frame);
    if (map.stamps.empty()) throw std::invalid_argument("No map keyframes");
    for (const auto* name : {"pose", "depth", "features.kpts", "features.mask",
                             "features.descps", "vlad_descriptor"}) {
        if (db.stamps(Scope::Frame, name) != map.stamps)
            throw std::invalid_argument(std::string("Incomplete map index: ") + name);
    }
    return map;
}

cv::Mat read_vlad(const MapStore& db, const NavigationMap& map, std::int64_t stamp) {
    const auto fields = db.read(Scope::Frame, stamp, {"vlad_descriptor"});
    const auto vlad = load(fields, "vlad_descriptor", "<f4", 1);
    if (vlad.total() != map.vlad_centres.total() || !cv::checkRange(vlad))
        throw std::invalid_argument("Invalid VLAD descriptor at " + std::to_string(stamp));
    return vlad.reshape(1, 1);
}

Keyframe read_keyframe(const MapStore& db, const NavigationMap& map,
                       std::int64_t stamp, std::uint64_t frame_id) {
    auto fields = db.read(Scope::Frame, stamp,
                          {"pose", "depth", "features.kpts", "features.descps", "features.mask"});
    if (auto scores = db.get(Scope::Frame, stamp, "features.scores"))
        fields.emplace("features.scores", std::move(*scores));
    return decode_keyframe(fields, stamp, frame_id, map.intrinsics);
}

}  // namespace tinynav::maps
