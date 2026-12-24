#include "maps/keyframe.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

using namespace tinynav::maps;

constexpr std::int64_t stamp = 1'791'054'787'359'498'704;
const cv::Matx33d intrinsics(200, 0, 2, 0, 200, 1, 0, 0, 1);

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

template <typename F>
void rejects(F operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Unexpectedly accepted invalid keyframe");
}

Keyframe sample() {
    Keyframe frame;
    frame.T_map_camera(1, 3) = 1.0 + 1e-13;
    frame.depth_meters = cv::Mat(3, 8, CV_32F, cv::Scalar(1.25)).colRange(2, 6);
    frame.depth_meters.at<float>(0, 1) = std::numeric_limits<float>::quiet_NaN();
    auto& f = frame.features;
    f.frame_id = 77;
    f.timestamp_ns = stamp;
    f.image_size = frame.depth_meters.size();
    f.intrinsics = intrinsics;
    f.valid = {1, 0, 1};
    f.keypoints = {{0.5f, 1.0f}, {-1.0f, -1.0f}, {3.25f, 2.0f}};
    f.descriptors = cv::Mat(3, 6, CV_32F, cv::Scalar(-0.5)).colRange(1, 5);
    f.descriptors.at<float>(2, 1) = 0.3125f;
    frame.scores = std::vector<float>{0.5f, 0.0f, 0.75f};
    return frame;
}

void check_encoded(const Keyframe& frame, const Fields& fields) {
    for (const auto& [name, array] : encode_keyframe(frame)) {
        const auto& original = fields.at(name);
        check(array.data == original.data && array.dtype == original.dtype && array.shape == original.shape,
              "Keyframe bytes changed");
    }
    check(fields.count("features.scores") == frame.scores.has_value(), "Score presence changed");
}

// Optional command-line arguments are migrated databases. This checks the
// actual frontend representation and never writes to a user map.
void check_database(const char* path) {
    MapStore db(path);
    cv::Matx33d K;
    const auto calibration = db.read(Scope::Map, 0, {"intrinsics"});
    const auto& k = calibration.at("intrinsics");
    check(k.dtype == "<f8" && k.shape == std::vector<int>{3, 3}, "Invalid map intrinsics");
    k.to_mat().copyTo(K);

    const auto stamps = db.stamps(Scope::Frame, "pose");
    check(!stamps.empty(), "No keyframes");
    std::uint64_t id = 0;
    for (const auto t : stamps) {
        auto fields = db.read(Scope::Frame, t,
                              {"pose", "depth", "features.kpts", "features.descps", "features.mask"});
        if (auto scores = db.get(Scope::Frame, t, "features.scores")) {
            fields.emplace("features.scores", std::move(*scores));
        }
        check_encoded(decode_keyframe(fields, t, ++id, K), fields);
    }
    std::cout << "Verified " << id << " keyframes in " << path << '\n';
}

void round_trip() {
    auto src = sample();
    auto fields = encode_keyframe(src);
    check(fields.size() == 6, "Missing keyframe field");
    check(fields.at("features.mask").dtype == "|b1", "Mask dtype changed");
    check(fields.at("features.kpts").shape == std::vector<int>{1, 3, 2}, "Keypoint layout");
    check(fields.at("features.descps").shape == std::vector<int>{1, 3, 4}, "Descriptor layout");
    fields["embedding"] = Array{"<f4", {2}, std::vector<std::uint8_t>(8)};
    src.depth_meters.setTo(0);
    src.features.descriptors.setTo(0);
    auto out = decode_keyframe(fields, stamp, 42, intrinsics);
    check(out.features.timestamp_ns == stamp && out.features.frame_id == 42, "Frame identity");
    check(out.features.keypoints == src.features.keypoints && out.features.valid == src.features.valid,
          "Feature slots changed");
    check(out.scores == src.scores, "Scores changed");
    check(out.T_map_camera(1, 3) == src.T_map_camera(1, 3), "Pose lost precision");
    check(out.features.descriptors.at<float>(2, 1) == 0.3125f, "Strided descriptors");
    check(std::isnan(out.depth_meters.at<float>(0, 1)) && out.depth_meters.at<float>(2, 3) == 1.25f,
          "Strided depth");
    check_encoded(out, fields);
    fields.clear();
    out.scores.reset();
    const auto sparse = encode_keyframe(out);
    check(!sparse.count("features.scores") && !decode_keyframe(sparse, stamp, 42, intrinsics).scores,
          "Absent scores must remain absent");
}

void malformed() {
    const auto fields = encode_keyframe(sample());
    auto malformed = [&](auto edit) {
        auto bad = fields;
        edit(bad);
        rejects([&] { decode_keyframe(bad, stamp, 11, intrinsics); });
    };
    malformed([](Fields& f) { f.erase("pose"); });
    malformed([](Fields& f) { f.at("features.mask").data[0] = 2; });
    malformed([](Fields& f) { f.at("features.kpts").shape = {1, 2, 3}; });
    malformed([](Fields& f) { f.at("features.descps").shape = {1, 4, 3}; });
    malformed([](Fields& f) { f.at("features.scores").dtype = "<i4"; });
    auto frame = sample();
    frame.features.valid[1] = 1;
    rejects([&] { encode_keyframe(frame); });
    frame = sample();
    frame.T_map_camera(0, 0) = -1;
    rejects([&] { encode_keyframe(frame); });
    frame = sample();
    frame.scores->pop_back();
    rejects([&] { encode_keyframe(frame); });
}

}  // namespace

int main(int argc, char** argv) {
    try {
        round_trip();
        malformed();
        for (int i = 1; i < argc; ++i) check_database(argv[i]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
