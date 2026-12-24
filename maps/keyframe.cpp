#include "maps/keyframe.hpp"

#include <algorithm>
#include <stdexcept>

namespace tinynav::maps {
namespace {

void validate(const Keyframe& frame) {
    const auto& f = frame.features;
    frontend::validate_features(f);
    if (f.keypoints.empty() ||
        std::any_of(f.valid.begin(), f.valid.end(), [](auto value) { return value > 1; })) {
        throw std::invalid_argument("Expected nonempty keyframe features with a boolean mask");
    }
    if (frame.scores && frame.scores->size() != f.keypoints.size()) {
        throw std::invalid_argument("Expected one score per keypoint slot");
    }
    if (frame.depth_meters.dims != 2 || frame.depth_meters.type() != CV_32FC1 ||
        frame.depth_meters.size() != f.image_size) {
        throw std::invalid_argument("Expected a float depth image aligned with the keyframe");
    }
    const auto& pose = frame.T_map_camera;
    const auto R = pose.get_minor<3, 3>(0, 0);
    if (!cv::checkRange(pose) ||
        cv::norm(pose.row(3) - cv::Matx14d(0, 0, 0, 1)) > 1e-8 ||
        cv::norm(R.t() * R - cv::Matx33d::eye()) > 1e-5 || cv::determinant(R) <= 0) {
        throw std::invalid_argument("Invalid keyframe camera pose");
    }
}

// A negative expected size denotes a variable, nonempty dimension.
const Array& field(const Fields& fields, const char* name, const char* dtype,
                   std::initializer_list<int> shape) {
    const auto it = fields.find(name);
    if (it == fields.end()) throw std::invalid_argument(std::string("Missing ") + name);
    const auto& a = it->second;
    if (a.dtype != dtype ||
        !std::equal(a.shape.begin(), a.shape.end(), shape.begin(), shape.end(),
                    [](int n, int expected) { return n > 0 && (expected < 0 || expected == n); })) {
        throw std::invalid_argument(std::string("Unexpected keyframe array type or shape: ") + name);
    }
    a.validate();
    return a;
}

}  // namespace

Fields encode_keyframe(const Keyframe& frame) {
    validate(frame);
    const auto& f = frame.features;
    const int n = static_cast<int>(f.keypoints.size());
    Fields out;
    out["pose"] = Array::from_mat(cv::Mat(frame.T_map_camera));
    out["depth"] = Array::from_mat(frame.depth_meters);
    out["features.mask"] = Array{"|b1", {1, n, 1}, f.valid};
    auto& points = out["features.kpts"];
    points = Array::from_mat(cv::Mat(f.keypoints).reshape(1, n));
    points.shape = {1, n, 2};
    auto& descriptors = out["features.descps"];
    descriptors = Array::from_mat(f.descriptors);
    descriptors.shape = {1, n, f.descriptors.cols};
    if (frame.scores) {
        auto& scores = out["features.scores"];
        scores = Array::from_mat(cv::Mat(*frame.scores));
        scores.shape = {1, n};
    }
    return out;
}

Keyframe decode_keyframe(const Fields& fields, std::int64_t stamp_ns,
                         std::uint64_t frame_id, const cv::Matx33d& intrinsics) {
    Keyframe out;
    field(fields, "pose", "<f8", {4, 4}).to_mat().copyTo(out.T_map_camera);
    out.depth_meters = field(fields, "depth", "<f4", {-1, -1}).to_mat();
    auto& f = out.features;
    f.timestamp_ns = stamp_ns;
    f.frame_id = frame_id;
    f.intrinsics = intrinsics;
    f.image_size = out.depth_meters.size();
    const auto& mask = field(fields, "features.mask", "|b1", {1, -1, 1});
    const int n = mask.shape[1];
    f.valid = mask.data;
    const auto points = field(fields, "features.kpts", "<f4", {1, n, 2}).to_mat();
    points.reshape(2, std::vector<int>{n, 1}).copyTo(f.keypoints);
    const auto& descriptors = field(fields, "features.descps", "<f4", {1, n, -1});
    f.descriptors = descriptors.to_mat().reshape(1, std::vector<int>{n, descriptors.shape[2]});
    if (fields.count("features.scores")) {
        field(fields, "features.scores", "<f4", {1, n}).to_mat().copyTo(out.scores.emplace());
    }
    validate(out);
    return out;
}

}  // namespace tinynav::maps
