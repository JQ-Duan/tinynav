#include "maps/raycast.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tinynav::maps {

cv::Mat raycast(const cv::Mat& depth, const cv::Matx44d& T, const cv::Matx33d& K,
                cv::Vec3i shape, cv::Vec3d origin, int step, double resolution,
                bool filter_ground, std::size_t* observed) {
    if (depth.empty() || depth.dims != 2 || depth.type() != CV_32FC1 || step <= 0 ||
        !cv::checkRange(K) || K(0,0) <= 0 || K(1,1) <= 0 || !cv::checkRange(T) ||
        !cv::checkRange(origin) || !std::isfinite(resolution) || resolution <= 0)
        throw std::invalid_argument("Invalid raycasting image, calibration or grid");

    cv::Vec3i start;
    for (int i = 0; i < 3; ++i) {
        const double p = (T(i, 3) - origin[i]) / resolution;
        if (!(p >= 0 && p < shape[i])) throw std::invalid_argument("Camera outside raycasting grid");
        start[i] = static_cast<int>(p);
    }
    cv::Mat grid(3, shape.val, CV_64F, cv::Scalar(0));
    std::size_t rays = 0;
    for (int row = 0; row < depth.rows; row += step) {
        const float* pixels = depth.ptr<float>(row);
        for (int col = 0; col < depth.cols; col += step) {
            const double z = pixels[col];
            if (!(z > 0) || !std::isfinite(z)) continue;
            const double x = (col - K(0,2)) * z / K(0,0);
            const double y = (row - K(1,2)) * z / K(1,1);
            const auto world = T * cv::Vec4d(x, y, z, 1);
            cv::Vec3i delta;
            int count = 0;
            for (int i = 0; i < 3; ++i) {
                const double d = std::floor((world[i] - origin[i]) / resolution) - start[i];
                if (!(std::abs(d) < std::numeric_limits<int>::max()/2)) {
                    count = 0;
                    break;
                }
                delta[i] = static_cast<int>(d);
                count = std::max(count, std::abs(delta[i]));
            }
            if (!count) continue;
            ++rays;
            // The camera starts inside a convex grid. Once a ray leaves,
            // none of its subsequent samples can land back in the grid.
            for (int j = 0; j <= count; ++j) {
                const double t = static_cast<double>(j) / count;
                const int ix = std::nearbyint(start[0] + t * delta[0]);
                const int iy = std::nearbyint(start[1] + t * delta[1]);
                const int iz = std::nearbyint(start[2] + t * delta[2]);
                if (ix < 0 || iy < 0 || iz < 0 ||
                    ix >= shape[0] || iy >= shape[1] || iz >= shape[2]) break;
                double& cell = grid.at<double>(ix, iy, iz);
                cell -= 0.05;
                if (j == count && !(filter_ground && y > 0)) cell += 0.2;
            }
        }
    }
    auto* evidence = grid.ptr<double>();
    for (std::size_t i = 0; i < grid.total(); ++i)
        evidence[i] = std::clamp(evidence[i], -0.1, 0.1);
    if (observed) *observed = rays;
    return grid;
}

}  // namespace tinynav::maps
