#include "frontend/features/geometry_checker.hpp"

#include <opencv2/calib3d.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tinynav::frontend;

void require(bool value, const char* expression, int line) {
    if (!value) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
    }
}

#define CHECK(expression) require(static_cast<bool>(expression), #expression, __LINE__)

struct Scene {
    FeatureSet reference;
    FeatureSet current;
    std::vector<FeatureMatch> matches;
    cv::Mat depth;
    cv::Mat mask;
    cv::Matx44d expected;
};

Scene scene() {
    Scene data;
    data.reference.frame_id = 5;
    data.reference.timestamp_ns = 1'000'000'000;
    data.current.frame_id = 8;
    data.current.timestamp_ns = 1'100'000'000;
    data.reference.image_size = data.current.image_size = cv::Size(640, 480);
    data.current.intrinsics = cv::Matx33d(420, 0, 320, 0, 430, 240, 0, 0, 1);
    data.reference.intrinsics = cv::Matx33d(450, 0, 310, 0, 460, 235, 0, 0, 1);
    data.reference.keypoints.resize(48);
    data.current.keypoints.resize(48);
    data.reference.valid.assign(48, 1);
    data.current.valid.assign(48, 1);
    data.reference.descriptors = cv::Mat(48, 4, CV_32F, cv::Scalar(0.5));
    data.current.descriptors = data.reference.descriptors.clone();
    data.depth = cv::Mat(480, 640, CV_32F,
                         cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    data.mask = cv::Mat::zeros(480, 640, CV_8U);
    cv::Matx33d rotation;
    cv::Rodrigues(cv::Vec3d(0.03, -0.04, 0.02), rotation);
    const cv::Vec3d translation(0.12, -0.04, 0.08);
    data.expected = cv::Matx44d::eye();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) data.expected(r, c) = rotation(r, c);
        data.expected(r, 3) = translation[r];
    }
    for (std::size_t i = 0; i < 48; ++i) {
        const auto reference_index = (i * 13) % 48;
        const auto current_index = (i * 7) % 48;
        const cv::Point2f pixel(80.3F + static_cast<float>(i % 8) * 60,
                               70.2F + static_cast<float>(i / 8) * 55);
        const float z = 2.0F + static_cast<float>((i * 11) % 19) * 0.12F;
        const cv::Vec3d current_point((pixel.x - 320) * z / 420,
                                      (pixel.y - 240) * z / 430, z);
        const auto reference_point = rotation * current_point + translation;
        const auto projected = data.reference.intrinsics * reference_point;
        data.reference.keypoints[reference_index] = cv::Point2f(
            static_cast<float>(projected[0] / projected[2]),
            static_cast<float>(projected[1] / projected[2]));
        data.current.keypoints[current_index] = pixel;
        data.depth.at<float>(static_cast<int>(pixel.y), static_cast<int>(pixel.x)) = z;
        data.mask.at<std::uint8_t>(static_cast<int>(pixel.y), static_cast<int>(pixel.x)) = 255;
        data.matches.push_back({reference_index, current_index, 0.9F});
    }
    return data;
}

GeometryResult check(const Scene& data, GeometryCheckerConfig config = {}) {
    return GeometryChecker(config).check(data.reference, data.current, data.matches,
                                          data.depth, data.mask);
}

void expect_no_constraint(const GeometryResult& result) {
    CHECK(result.status != GeometryStatus::Ready);
    CHECK(!result.T_reference_current);
    CHECK(result.inlier_matches.empty());
    CHECK(result.points_current.empty());
    CHECK(result.points_reference.empty());
}

void pose_direction_and_indices() {
    const auto data = scene();
    const auto result = check(data);
    CHECK(result.status == GeometryStatus::Ready);
    CHECK(result.T_reference_current.has_value());
    CHECK(result.input_match_count == 48);
    CHECK(result.correspondence_count == 48);
    CHECK(result.inlier_count == 48);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            CHECK(std::abs((*result.T_reference_current)(r, c) - data.expected(r, c)) < 1e-4);
        }
    }
    for (std::size_t i = 0; i < result.inlier_matches.size(); ++i) {
        const auto& match = result.inlier_matches[i];
        CHECK(result.points_reference[i] == data.reference.keypoints[match.reference_index]);
        const auto& pixel = data.current.keypoints[match.current_index];
        CHECK(std::abs(result.points_current[i].x / result.points_current[i].z * 420 + 320 -
                       pixel.x) < 1e-4);
        CHECK(std::abs(result.points_current[i].y / result.points_current[i].z * 430 + 240 -
                       pixel.y) < 1e-4);
    }
}

void outliers_and_depth_filtering() {
    auto data = scene();
    for (std::size_t i = 0; i < 8; ++i) {
        data.reference.keypoints[data.matches[i].reference_index] += cv::Point2f(35, 40);
    }
    const auto invalidate = [&](std::size_t i, float depth) {
        const auto& p = data.current.keypoints[data.matches[i].current_index];
        data.depth.at<float>(static_cast<int>(p.y), static_cast<int>(p.x)) = depth;
    };
    invalidate(8, 0.0F);
    invalidate(9, std::numeric_limits<float>::quiet_NaN());
    invalidate(10, std::numeric_limits<float>::infinity());
    invalidate(11, 10.0F);
    invalidate(12, 0.05F);
    const auto& masked = data.current.keypoints[data.matches[13].current_index];
    data.mask.at<std::uint8_t>(static_cast<int>(masked.y), static_cast<int>(masked.x)) = 0;
    data.current.valid[data.matches[14].current_index] = 0;
    data.reference.valid[data.matches[15].reference_index] = 0;
    const auto result = check(data);
    CHECK(result.status == GeometryStatus::Ready);
    CHECK(result.correspondence_count == 40);
    CHECK(result.inlier_count >= 30);
    for (const auto& match : result.inlier_matches) {
        for (std::size_t i = 0; i < 16; ++i) {
            CHECK(match.reference_index != data.matches[i].reference_index);
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            CHECK(std::abs((*result.T_reference_current)(r, c) - data.expected(r, c)) < 1e-3);
        }
    }
}

void missing_and_duplicate_correspondences() {
    auto data = scene();
    data.matches.clear();
    auto result = check(data);
    CHECK(result.status == GeometryStatus::InsufficientCorrespondences);
    expect_no_constraint(result);
    data = scene();
    data.matches.resize(5);
    result = check(data);
    CHECK(result.status == GeometryStatus::InsufficientCorrespondences);
    expect_no_constraint(result);
    data = scene();
    const auto repeated = data.matches[0];
    data.matches.assign(100, repeated);
    data.matches.push_back({std::numeric_limits<std::size_t>::max(), 0, 1});
    data.matches.push_back({1, std::numeric_limits<std::size_t>::max(), 1});
    result = check(data);
    CHECK(result.status == GeometryStatus::InsufficientCorrespondences);
    CHECK(result.correspondence_count == 1);
    expect_no_constraint(result);
    data = scene();
    data.depth.setTo(cv::Scalar(0));
    result = check(data);
    CHECK(result.correspondence_count == 0);
    expect_no_constraint(result);
}

void malformed_inputs_and_config() {
    auto data = scene();
    data.depth = cv::Mat(480, 640, CV_16U, cv::Scalar(3000));
    auto result = check(data);
    CHECK(result.status == GeometryStatus::InvalidInput);
    expect_no_constraint(result);
    data = scene();
    data.mask = cv::Mat(1, 1, CV_8U, cv::Scalar(1));
    result = check(data);
    CHECK(result.status == GeometryStatus::InvalidInput);
    expect_no_constraint(result);
    data = scene();
    data.current.intrinsics(0, 0) = 0;
    result = check(data);
    CHECK(result.status == GeometryStatus::InvalidInput);
    expect_no_constraint(result);
    data = scene();
    data.current.keypoints[0].x = std::numeric_limits<float>::quiet_NaN();
    result = check(data);
    CHECK(result.status == GeometryStatus::InvalidInput);
    expect_no_constraint(result);
    GeometryCheckerConfig config;
    config.min_inliers = 5;
    bool threw = false;
    try { GeometryChecker checker(config); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

void degenerate_geometry_and_min_inliers() {
    auto data = scene();
    for (std::size_t i = 0; i < data.matches.size(); ++i) {
        const auto& match = data.matches[i];
        const cv::Point2f pixel(100 + static_cast<float>(i) * 5, 120);
        data.current.keypoints[match.current_index] = pixel;
        data.reference.keypoints[match.reference_index] = pixel;
        data.depth.at<float>(120, static_cast<int>(pixel.x)) = 2;
        data.mask.at<std::uint8_t>(120, static_cast<int>(pixel.x)) = 255;
    }
    auto result = check(data);
    CHECK(result.status == GeometryStatus::DegenerateGeometry);
    expect_no_constraint(result);
    data = scene();
    for (std::size_t i = 0; i < 8; ++i) {
        data.reference.keypoints[data.matches[i].reference_index] += cv::Point2f(35, 40);
    }
    GeometryCheckerConfig config;
    config.min_inliers = 45;
    result = check(data, config);
    CHECK(result.status == GeometryStatus::InsufficientInliers);
    CHECK(result.inlier_count >= 30 && result.inlier_count < 45);
    expect_no_constraint(result);
}

}  // namespace

int main() {
    try {
        pose_direction_and_indices();
        outliers_and_depth_filtering();
        missing_and_duplicate_correspondences();
        malformed_inputs_and_config();
        degenerate_geometry_and_min_inliers();
        std::cout << "5 geometry test groups passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
