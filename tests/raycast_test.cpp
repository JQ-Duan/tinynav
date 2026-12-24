#include "maps/raycast.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("Raycasting regression");
}
}  // namespace

int main() {
    using tinynav::maps::raycast;
    const cv::Vec3i size{5, 5, 6};
    const cv::Vec3d origin{-2, -2, 0};
    const auto T = cv::Matx44d::eye();
    const cv::Matx33d K(2,0,0, 0,2,0, 0,0,1);
    cv::Mat depth = cv::Mat::zeros(2, 6, CV_32F);
    cv::Mat patch = depth.colRange(0, 2);
    patch.at<float>(0,0) = std::numeric_limits<float>::quiet_NaN();
    patch.at<float>(0,1) = -1;
    patch.at<float>(1,0) = 2;
    std::size_t rays = 0;
    const auto grid = raycast(patch, T, K, size, origin, 1, 1, false, &rays);
    check(rays == 1 && grid.type() == CV_64F && grid.dims == 3);
    check(grid.at<double>(2,2,0) == -0.05);
    check(grid.at<double>(2,2,1) == -0.05);  // Round 2.5 to even.
    check(grid.at<double>(2,3,2) == 0.1);
    const auto floor = raycast(patch, T, K, size, origin, 1, 1, true);
    check(floor.at<double>(2,3,2) == -0.05);
    patch.at<float>(0,0) = 10000;
    const auto far = raycast(patch, T, K, size, origin, 2, 1, false, &rays);
    check(rays == 1 && far.at<double>(2,2,5) == -0.05);
    check(far.at<double>(2,3,2) == 0);
    patch.setTo(2);
    const auto clipped = raycast(patch, T, K, size, origin, 1, 1, false, &rays);
    check(rays == 4 && clipped.at<double>(2,2,0) == -0.1);
    try {
        raycast(patch, T, K, size, origin, 0, 1, false);
        return 1;
    } catch (const std::invalid_argument&) {
        return 0;
    }
}
