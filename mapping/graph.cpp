#include "mapping/detail.hpp"

#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearEquality.h>
#include <gtsam/slam/BetweenFactor.h>

#include <cmath>
#include <stdexcept>

namespace tinynav::mapping::detail {
namespace {

gtsam::Pose3 pose(const cv::Matx44d& v) {
    gtsam::Matrix4 m;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) m(i, j) = v(i, j);
    return gtsam::Pose3(m);
}

}  // namespace

Poses optimize(const Poses& initial, const std::vector<Edge>& edges, int iterations) {
    if (initial.size() < 2) return initial;
    using namespace gtsam;
    Values values;
    NonlinearFactorGraph graph;
    for (std::size_t i = 0; i < initial.size(); ++i) values.insert(i, pose(initial[i]));
    graph.emplace_shared<NonlinearEquality<Pose3>>(0, pose(initial.front()));

    // GTSAM orders rotations before translations. Retain TinyNav's 30:10
    // weights; robustify the non-consecutive, image-derived constraints.
    Vector6 sigmas;
    sigmas << 1.0 / 30, 1.0 / 30, 1.0 / 30, 0.1, 0.1, 0.1;
    const SharedNoiseModel odom = noiseModel::Diagonal::Sigmas(sigmas);
    const SharedNoiseModel robust = noiseModel::Robust::Create(
        noiseModel::mEstimator::Huber::Create(3.0), odom);
    for (const auto& edge : edges) {
        graph.emplace_shared<BetweenFactor<Pose3>>(
            edge.reference, edge.current, pose(edge.T_reference_current), edge.loop ? robust : odom);
    }

    LevenbergMarquardtParams parameters;
    parameters.maxIterations = iterations;
    const auto solution = LevenbergMarquardtOptimizer(graph, values, parameters).optimize();
    const double error = graph.error(solution);
    if (!std::isfinite(error) || error > graph.error(values) + 1e-6)
        throw std::runtime_error("Unstable mapping pose graph");
    Poses result = initial;
    for (std::size_t i = 1; i < result.size(); ++i) {
        const auto m = solution.at<Pose3>(i).matrix();
        if (!m.allFinite()) throw std::runtime_error("Non-finite pose graph result");
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) result[i](r, c) = m(r, c);
    }
    return result;
}

}  // namespace tinynav::mapping::detail
