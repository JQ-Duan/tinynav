#include "backend/route.hpp"

#include <json/json.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace tinynav::backend {
namespace {

double xy(const Point& delta) { return std::hypot(delta[0], delta[1]); }

using Cell = cv::Vec3i;
constexpr double bins[] = {0.2, 0.5, 1, 2, 5, 10};

struct SearchGrid {
    const maps::NavigationMap& map;
    const uchar* occupancy;
    const float* sdf;
    int nx, ny, nz;

    int id(const Cell& c) const {
        return (c[0] * ny + c[1]) * nz + c[2];
    }
    Cell cell(int id) const {
        return {id / (ny * nz), (id / nz) % ny, id % nz};
    }
    int locate(const Point& p) const {
        Cell idx;
        for (int i = 0; i < 3; ++i) {
            const double x = (p[i] - map.origin[i]) / map.resolution_m;
            if (!(x >= 0 && x < map.sdf_map.size[i])) return -1;
            idx[i] = static_cast<int>(x);
        }
        return occupancy[id(idx)] == 2 ? -1 : id(idx);
    }
    // The original's seven queues are equivalent to a lexicographic heap
    // on (SDF bucket, goal heuristic, x, y, z). No goal: seek SDF < 0.2 m.
    std::vector<int> search(int start, int destination = -1) const {
        const Cell goal = destination < 0 ? Cell() : cell(destination);
        using Item = std::tuple<int, double, int>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
        std::vector<int> parent(map.sdf_map.total(), -1);
        auto push = [&](int prev, int next) {
            if (parent[next] != -1 || occupancy[next] == 2) return;
            parent[next] = prev;
            if (destination < 0) {
                open.emplace(0, sdf[next], next);
            } else {
                const int bucket = std::upper_bound(std::begin(bins), std::end(bins), sdf[next]) -
                                   std::begin(bins);
                const auto delta = cell(next) - goal;
                const double cost = (cv::norm(delta) + 20 * std::abs(delta[2])) * map.resolution_m;
                open.emplace(bucket, cost, next);
            }
        };
        push(start, start);
        while (!open.empty()) {
            const int current = std::get<2>(open.top());
            open.pop();
            if (destination < 0 ? sdf[current] < 0.2 : current == destination) {
                std::vector<int> path;
                for (int v = current; ; v = parent[v]) {
                    path.push_back(v);
                    if (v == start) break;
                }
                std::reverse(path.begin(), path.end());
                return path;
            }
            const auto c = cell(current);
            for (int x = std::max(0, c[0]-1); x <= std::min(nx-1, c[0]+1); ++x)
                for (int y = std::max(0, c[1]-1); y <= std::min(ny-1, c[1]+1); ++y)
                    for (int z = std::max(0, c[2]-1); z <= std::min(nz-1, c[2]+1); ++z)
                        push(current, id({x,y,z}));
        }
        return {};
    }
};

}  // namespace

Route parse_pois(const std::string& json) {
    Json::CharReaderBuilder options;
    Json::CharReaderBuilder::strictMode(&options.settings_);
    std::unique_ptr<Json::CharReader> reader(options.newCharReader());
    Json::Value object;
    std::string error;
    if (!reader->parse(json.data(), json.data() + json.size(), &object, &error) ||
        !object.isObject()) throw std::invalid_argument("Expected a JSON object of POIs");
    std::map<int, Point> sorted;
    for (const auto& key : object.getMemberNames()) {
        int id{};
        const auto parsed = std::from_chars(key.data(), key.data() + key.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != key.data() + key.size() ||
            id < 0 || sorted.count(id)) throw std::invalid_argument("Invalid POI index");
        const auto& p = object[key]["position"];
        if (!p.isArray() || p.size() != 3) throw std::invalid_argument("Expected POI position [x,y,z]");
        Point point;
        for (int i = 0; i < 3; ++i) {
            if (!p[i].isNumeric() || !std::isfinite(p[i].asDouble()))
                throw std::invalid_argument("Expected finite POI coordinates");
            point[i] = p[i].asDouble();
        }
        sorted.emplace(id, point);
    }
    Route route;
    for (const auto& entry : sorted) route.push_back(entry.second);
    return route;
}

Route global_plan(const maps::NavigationMap& map, const Point& start, const Point& goal) {
    const auto& sdf = map.sdf_map;
    const auto& occ = map.occupancy_grid;
    if (sdf.empty() || sdf.dims != 3 || occ.size != sdf.size ||
        sdf.type() != CV_32FC1 || occ.type() != CV_8UC1 || !sdf.isContinuous() ||
        !occ.isContinuous() || sdf.total() > std::numeric_limits<int>::max() ||
        !std::isfinite(map.resolution_m) || map.resolution_m <= 0 ||
        !cv::checkRange(sdf, true, nullptr, 0.0) ||
        !cv::checkRange(occ, true, nullptr, 0.0, 3.0))
        throw std::invalid_argument("Invalid occupancy or SDF grid");
    SearchGrid grid{map, occ.ptr<uchar>(), sdf.ptr<float>(), sdf.size[0], sdf.size[1], sdf.size[2]};
    const int from = grid.locate(start), to = grid.locate(goal);
    if (from < 0 || to < 0) return {};
    auto first = grid.search(from);
    if (first.empty()) return {};
    const auto last = grid.search(to);
    if (last.empty()) return {};
    const auto link = grid.search(first.back(), last.back());
    if (link.empty()) return {};
    first.insert(first.end(), link.begin()+1, link.end());
    first.insert(first.end(), last.rbegin()+1, last.rend());
    Route result;
    result.reserve(first.size());
    for (int id : first)
        result.emplace_back(Point(grid.cell(id)) * map.resolution_m + Point(map.origin));
    return result;
}

bool reached(const Point& position, const Point& goal) {
    return xy(position - goal) < 0.5 && std::abs(position[2] - goal[2]) < 2;
}

PathSample sample_path(const Route& path, const Point& position) {
    if (path.empty()) throw std::invalid_argument("Empty navigation path");
    auto closest = std::min_element(path.begin(), path.end(), [&](const auto& a, const auto& b) {
        return xy(a - position) < xy(b - position);
    });
    PathSample out{path.back(), xy(*closest - position), 0};
    double ahead = out.lateral_error;
    bool selected = false;
    for (auto it = closest; it != path.end()-1; ++it) {
        if (!selected && ahead > 2.5) {
            selected = true;
            out.target = *it;
        }
        const Point delta = it[1] - *it;
        ahead += xy(delta);
        out.remaining += cv::norm(delta);
    }
    return out;
}

void LegProgress::update(double remaining, double now) {
    if (!initial) {
        initial = remaining;
        start = now;
    }
    const double covered = *initial - remaining;
    if (*initial > 0) percent = std::clamp(100 * covered / *initial, 0.0, 100.0);
    if (covered > 0.1 && now - start > 1) estimate = remaining * (now - start) / covered;
}

std::string LegProgress::message(std::size_t index, double remaining, bool done) const {
    Json::Value result;
    result["poi_index"] = Json::UInt64(index);
    result["percent"] = done ? 100.0 : std::round(percent * 10) / 10;
    result["path_remaining_m"] = std::round(remaining * 100) / 100;
    result["path_total_m"] = std::round(initial.value_or(0) * 100) / 100;
    result["estimated_remaining_s"] = done ? 0.0 : std::round(estimate * 10) / 10;
    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    return Json::writeString(writer, result);
}

}  // namespace tinynav::backend
