#pragma once

#include "mapping/mapping.hpp"

namespace tinynav::mapping::detail {

using Stamps = std::vector<std::int64_t>;
using Poses = std::vector<cv::Matx44d>;

struct Appearance {
    cv::Mat embedding;  // One unit-length row for proposing loops.
    cv::Mat tokens;     // One unit-length row per patch for VLAD.
};

Appearance describe(const cv::Mat& gray, infrastructure::InferenceSession* session);
cv::Mat vocabulary(const maps::MapStore& db, const Stamps& stamps);
cv::Mat vlad(const cv::Mat& tokens, const cv::Mat& centres);

struct Edge {
    std::size_t reference;
    std::size_t current;
    cv::Matx44d T_reference_current;
    bool loop;
};

Poses optimize(const Poses& initial, const std::vector<Edge>& edges, int iterations);

struct Grid {
    cv::Mat occupancy;
    cv::Mat distance;
    cv::Vec4f origin_resolution;
    cv::Mat preview;
};

Grid build_grid(const maps::MapStore& db, const cv::Matx33d& intrinsics,
                const Stamps& stamps, const Poses& poses);

}  // namespace tinynav::mapping::detail
