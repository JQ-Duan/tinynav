#include "backend/planning.hpp"
#include "maps/raycast.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace tinynav::backend {
namespace {

constexpr int steps = 31;
constexpr double dt = 0.1;

Point direction(const Pose& camera) {
    auto f = camera.rotation() * Point(0, 0, 1);
    f[2] = 0;
    const double length = cv::norm(f);
    return length > 1e-6 ? f / length : Point(1, 0, 0);
}

Trajectory simulate(const Pose& start, Speed speed) {
    const double c = std::cos(speed.yaw * dt), s = std::sin(speed.yaw * dt);
    const cv::Matx33d increment(c,0,s, 0,1,0, -s,0,c);
    auto p = start.translation();
    auto R = start.rotation();
    Trajectory out;
    out.reserve(steps);
    for (int i = 0; i < steps; ++i) {
        R = R * increment;
        p += R * Point(0, 0, speed.linear * dt);
        if (i) p[2] = out.front().translation()[2];
        out.emplace_back(R, p);
    }
    return out;
}

double heading_error(const Pose& end, const Point& delta) {
    const auto R = end.rotation();
    const double yaw = std::atan2(R(1,0), R(0,0)) + CV_PI / 2;
    return std::abs(std::remainder(std::atan2(delta[1], delta[0]) - yaw, 2 * CV_PI));
}

}  // namespace

LocalPlanner::LocalPlanner(Robot robot) : robot_(robot) {
    const int shape[] = {extent, extent, layers};
    occupancy_ = cv::Mat::zeros(3, shape, CV_64F);
}

void LocalPlanner::roll(const Point& camera) {
    const Point centre = origin_ + 0.5 * resolution * Point(extent, extent, layers);
    if (cv::norm(camera - centre) <= 0.1) return;
    cv::Range src[3], dst[3];
    bool overlap = true;
    for (int i = 0; i < 3; ++i) {
        const int n = occupancy_.size[i];
        const double shift = std::nearbyint((camera[i] - centre[i]) / resolution);
        origin_[i] += shift * resolution;
        if (std::abs(shift) >= n) {
            overlap = false;
            continue;
        }
        const int offset = static_cast<int>(shift);
        src[i] = cv::Range(std::max(0, offset), n + std::min(0, offset));
        dst[i] = cv::Range(std::max(0, -offset), n - std::max(0, offset));
    }
    cv::Mat moved = cv::Mat::zeros(3, occupancy_.size.p, CV_64F);
    if (overlap) occupancy_(src).copyTo(moved(dst));
    occupancy_ = std::move(moved);
}

void LocalPlanner::project_obstacles(double camera_z) {
    obstacles_ = cv::Mat::zeros(extent, extent, CV_8U);
    for (int x = 0; x < extent; ++x) {
        for (int y = 0; y < extent; ++y) {
            const auto* column = occupancy_.ptr<double>(x, y);
            int low = layers, high = -1;
            for (int z = 0; z < layers; ++z) {
                const double rel = origin_[2] + (z + 0.5) * resolution - camera_z;
                if (rel < robot_.z_bottom || rel > robot_.z_top || column[z] <= 0.1) continue;
                low = std::min(low, z);
                high = z;
            }
            if ((high - low) * resolution >= 0.2) obstacles_.at<uchar>(x, y) = 255;
        }
    }
    cv::dilate(obstacles_, obstacles_, cv::getStructuringElement(cv::MORPH_CROSS, {3,3}),
               {-1,-1}, 2);
    cv::distanceTransform(~obstacles_, distances_, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    distances_ *= resolution;
}

bool LocalPlanner::update(const cv::Mat& depth, const cv::Matx33d& K, const Pose& camera) {
    if (!cv::checkRange(camera.matrix)) return false;
    roll(camera.translation());
    std::size_t rays{};
    const auto delta = maps::raycast(depth, camera.matrix, K, {extent, extent, layers}, origin_,
                               10, resolution, false, &rays);
    if (!rays) {
        distances_.release();
        obstacles_.release();
        return false;
    }
    auto* data = occupancy_.ptr<double>();
    const auto* added = delta.ptr<double>();
    for (std::size_t i = 0; i < occupancy_.total(); ++i)
        data[i] = std::clamp(0.99 * data[i] + added[i], -0.2, 0.2);
    project_obstacles(camera.translation()[2]);
    return true;
}

double LocalPlanner::front_clearance(const Point& centre, Point f) const {
    const double w = robot_.width * 0.5;
    for (int i = 0; i <= 10; ++i) {
        const double d = robot_.length * 0.5 + i * resolution;
        for (double v : {-w, 0.0, w}) {
            const int x = std::floor((centre[0] + f[0]*d - f[1]*v - origin_[0]) / resolution);
            const int y = std::floor((centre[1] + f[1]*d + f[0]*v - origin_[1]) / resolution);
            if (x >= 0 && y >= 0 && x < extent && y < extent && obstacles_.at<uchar>(x, y))
                return i * resolution;
        }
    }
    return 1.5;
}

double LocalPlanner::collision_cost(const Trajectory& path) const {
    double minimum = std::numeric_limits<double>::infinity();
    int closest = 0;
    for (int i = 0; i < steps; ++i) {
        const auto f = direction(path[i]);
        const auto a = 0.5 * robot_.length * f;
        const auto b = 0.5 * robot_.width * Point(-f[1], f[0], 0);
        const auto centre = path[i].translation() - origin_;
        for (const auto& p : {centre, centre+a+b, centre+a-b, centre-a+b, centre-a-b}) {
            const int x = std::floor(p[0] / resolution), y = std::floor(p[1] / resolution);
            if (x < 0 || x >= extent || y < 0 || y >= extent) continue;
            const double d = distances_.at<float>(x, y);
            if (d < 1e-3) return std::numeric_limits<double>::infinity();
            if (d < minimum) {
                minimum = d;
                closest = i;
            }
        }
    }
    if (minimum > robot_.safety_radius) return 0;
    return (1.0 - double(closest) / steps) / (minimum + 1e-3);
}

Trajectory LocalPlanner::plan(const Pose& camera, const Point& target) {
    if (distances_.empty() || !cv::checkRange(target) || !cv::checkRange(camera.matrix))
        return {};
    const Point centre = camera.translation() - camera.rotation() * robot_.camera_offset;
    const Pose start(camera.rotation(), centre);
    reverse_ = front_clearance(centre, direction(start)) <= (reverse_ ? 0.45 : 0.30) + 1e-10;
    double best = std::numeric_limits<double>::infinity();
    Speed chosen;
    Trajectory path;
    auto consider = [&](Speed v) {
        const auto candidate = simulate(start, v);
        const auto delta = target - candidate.back().translation();
        const double distance = cv::norm(delta);
        const double cost = 2000 * collision_cost(candidate) + 1000 * distance +
            100 * heading_error(candidate.back(), delta) * std::min(1.0, distance / 2) +
            10 * std::abs(previous_.linear - v.linear) + 10 * std::abs(previous_.yaw - v.yaw) +
            (reverse_ != (v.linear < 0) ? 1e9 : 0);
        if (cost < best) {
            best = cost;
            chosen = v;
            path = {candidate[0], candidate[10], candidate[20], candidate[30]};
        }
    };
    for (int i = 0; i < 7; ++i)
        for (int j = -7; j <= 7; ++j)
            consider({robot_.max_linear * i / 6, robot_.max_angular * j / 7});
    consider({-std::min(0.3, robot_.max_linear), 0});
    previous_ = chosen;
    return path;
}

std::array<Point, 4> LocalPlanner::footprint(const Pose& camera) const {
    const auto centre = camera.translation() - camera.rotation() * robot_.camera_offset;
    const auto a = camera.rotation() * Point(0, 0, 0.5 * robot_.length);
    const auto b = camera.rotation() * Point(0.5 * robot_.width, 0, 0);
    return {centre+a+b, centre+a-b, centre-a-b, centre-a+b};
}

const cv::Mat& LocalPlanner::obstacle_mask() const { return obstacles_; }
const cv::Mat& LocalPlanner::distance_field() const { return distances_; }
const cv::Mat& LocalPlanner::voxels() const { return occupancy_; }
Point LocalPlanner::origin() const { return origin_; }

}  // namespace tinynav::backend
