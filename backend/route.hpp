#pragma once

#include "backend/planning.hpp"
#include "maps/navigation_map.hpp"

namespace tinynav::backend {

using Route = std::vector<Point>;

// Match cmd_pois and pois.json numeric order. {} cancels navigation.
Route parse_pois(const std::string& json);

// Search around each endpoint, then join them preferentially along the
// mapping trajectory. An empty path means no traversable connection.
Route global_plan(const maps::NavigationMap& map, const Point& start, const Point& goal);
bool reached(const Point& position, const Point& goal);

struct PathSample {
    Point target;
    double lateral_error;
    double remaining;
};

PathSample sample_path(const Route& path, const Point& position);

struct LegProgress {
    std::optional<double> initial;
    double start{}, percent{}, estimate{-1};
    void update(double remaining, double now);
    std::string message(std::size_t index, double remaining, bool done = false) const;
};

}  // namespace tinynav::backend
