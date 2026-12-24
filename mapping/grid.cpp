#include "mapping/detail.hpp"
#include "maps/raycast.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tinynav::mapping::detail {
namespace {

// Exact squared Euclidean distance transform along one strided axis. Each
// finite input is the vertex of a parabola; retain their lower envelope.
class DistanceLine {
public:
    explicit DistanceLine(int size) : sites_(size), offsets_(size), start_(size) {}

    void update(float* line, int size, std::size_t stride) {
        int last = -1;
        for (int q = 0; q < size; ++q) {
            const double cost = line[q * stride];
            if (!std::isfinite(cost)) continue;
            double s = 0;
            while (last >= 0) {
                const double p = sites_[last];
                s = (cost - offsets_[last]) / (2 * (q - p)) + (q + p) * 0.5;
                if (s > start_[last]) break;
                --last;
            }
            ++last;
            start_[last] = last == 0 ? -std::numeric_limits<double>::infinity() : s;
            sites_[last] = q;
            offsets_[last] = cost;
        }
        if (last < 0) return;
        int k = 0;
        for (int q = 0; q < size; ++q) {
            while (k < last && start_[k + 1] < q) ++k;
            const double delta = q - sites_[k];
            line[q * stride] = static_cast<float>(offsets_[k] + delta * delta);
        }
    }

private:
    std::vector<int> sites_;
    std::vector<double> offsets_, start_;
};

void trajectory_distance(cv::Mat& distance, double resolution) {
    for (int axis = 2; axis >= 0; --axis) {
        const int length = distance.size[axis];
        const std::size_t stride = distance.step1(axis);
        DistanceLine envelope(length);
        for (std::size_t base = 0; base < distance.total(); base += length * stride)
            for (std::size_t j = 0; j < stride; ++j)
                envelope.update(distance.ptr<float>() + base + j, length, stride);
    }
    auto* values = distance.ptr<float>();
    for (std::size_t j = 0; j < distance.total(); ++j)
        values[j] = static_cast<float>(std::sqrt(static_cast<double>(values[j])) * resolution);
}

}  // namespace

Grid build_grid(const maps::MapStore& db, const cv::Matx33d& intrinsics,
                const Stamps& stamps, const Poses& poses) {
    if (poses.empty() || stamps.size() != poses.size())
        throw std::invalid_argument("Need one pose for every mapping keyframe");

    constexpr double resolution = 0.1;
    const cv::Vec3i block(100, 100, 20);
    cv::Vec3i size;
    cv::Vec3d origin;
    std::size_t voxels = 1;
    for (int d = 0; d < 3; ++d) {
        double low = poses.front()(d, 3), high = low;
        for (const auto& pose : poses) {
            low = std::min(low, pose(d, 3));
            high = std::max(high, pose(d, 3));
        }
        low = std::floor(low / resolution) * resolution;
        high = std::ceil(high / resolution) * resolution;
        origin[d] = low - 0.5 * block[d] * resolution;
        const double n = std::ceil((high - low) / resolution + block[d]);
        // Cap the temporary evidence and distance volumes before allocation.
        constexpr std::size_t max_voxels = 128u * 1024 * 1024;
        if (!std::isfinite(n) || n < block[d] || n > max_voxels / voxels)
            throw std::length_error("Map volume too large, check trajectory and units");
        size[d] = static_cast<int>(n);
        voxels *= size[d];
    }
    cv::Mat evidence(3, size.val, CV_32F, cv::Scalar(0));
    Grid result;
    result.origin_resolution = {static_cast<float>(origin[0]), static_cast<float>(origin[1]),
                                static_cast<float>(origin[2]), static_cast<float>(resolution)};
    result.distance = cv::Mat(3, size.val, CV_32F, cv::Scalar(std::numeric_limits<float>::infinity()));
    for (std::size_t i = 0; i < poses.size(); ++i) {
        const auto& T = poses[i];
        cv::Vec3d corner;
        cv::Vec3i offset, seed;
        for (int d = 0; d < 3; ++d) {
            corner[d] = std::floor(T(d, 3) / resolution) * resolution - 0.5 * block[d] * resolution;
            offset[d] = cvRound((corner[d] - origin[d]) / resolution);
            if (offset[d] < 0 || offset[d] > size[d] - block[d])
                throw std::out_of_range("Local raycasting volume outside global map");
            seed[d] = std::clamp(cvRound((static_cast<float>(T(d, 3)) - origin[d]) / resolution),
                                 0, size[d] - 1);
        }
        result.distance.at<float>(seed) = 0;
        const auto depth = db.read(maps::Scope::Frame, stamps[i], {"depth"}).at("depth").to_mat();
        auto local = maps::raycast(depth, T, intrinsics, block, corner, 10, resolution, true);
        for (int x = 0; x < block[0]; ++x) {
            for (int y = 0; y < block[1]; ++y) {
                auto* destination = evidence.ptr<float>(x + offset[0], y + offset[1]) + offset[2];
                const auto* ray = local.ptr<double>(x, y);
                for (int z = 0; z < block[2]; ++z) destination[z] += ray[z];
            }
        }
    }

    // This SDF measures distance to the recorded keyframe trajectory. It is
    // distinct from a local planner's obstacle-clearance distance field.
    trajectory_distance(result.distance, resolution);
    result.occupancy = cv::Mat(3, size.val, CV_8U);
    result.preview = cv::Mat(size[0], size[1], CV_8U);
    for (int x = 0; x < size[0]; ++x) {
        for (int y = 0; y < size[1]; ++y) {
            const auto* votes = evidence.ptr<float>(x, y);
            auto* cells = result.occupancy.ptr<std::uint8_t>(x, y);
            int highest = 0;
            for (int z = 0; z < size[2]; ++z) {
                cells[z] = votes[z] > 0 ? 2 : (votes[z] < 0 ? 1 : 0);
                highest = std::max(highest, int(cells[z]));
            }
            result.preview.at<std::uint8_t>(x, y) = highest * 255 / 2;
        }
    }
    return result;
}

}  // namespace tinynav::mapping::detail
