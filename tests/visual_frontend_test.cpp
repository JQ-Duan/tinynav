#include "frontend/features/visual_frontend.hpp"

#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tinynav::frontend;
using namespace tinynav::infrastructure;

void require(bool passed, const char* expression, int line) {
    if (!passed) throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
}
#define CHECK(expression) require(static_cast<bool>(expression), #expression, __LINE__)

class FakeSession final : public InferenceSession {
public:
    std::vector<TensorSpec> specifications;
    TensorMap output;
    bool fail{};
    int calls{};
    std::vector<TensorSpec> inputs() const override { return specifications; }
    TensorMap run(const TensorMap&) override {
        ++calls;
        if (fail) throw std::runtime_error("synthetic inference failure");
        return output;
    }
};

struct Fixture {
    PreparedFrame frame;
    FeatureSet reference;
    FakeSession superpoint;
    FakeSession lightglue;

    Fixture() {
        const cv::Matx33d k(120, 0, 120, 0, 130, 80, 0, 0, 1);
        frame.id = 8;
        frame.timestamp_ns = 200;
        frame.imu_start_ns = 100;
        frame.imu_end_ns = 200;
        frame.imu = {{100, {0.1, 0.2, 9.8}, {0.01, 0.02, 0.03}},
                     {200, {0.2, 0.3, 9.7}, {0.02, 0.03, 0.04}}};
        frame.left_gray = cv::Mat(160, 240, CV_8UC1, cv::Scalar(120));
        frame.right_gray = frame.left_gray.clone();
        frame.depth_meters = cv::Mat::zeros(160, 240, CV_32FC1);
        frame.depth_valid_mask = cv::Mat::zeros(160, 240, CV_8UC1);
        frame.calibration.width = 240;
        frame.calibration.height = 160;
        frame.calibration.left_intrinsics = k;
        frame.calibration.right_intrinsics = k;
        frame.calibration.baseline_m = 0.12;
        reference.frame_id = 3;
        reference.timestamp_ns = 100;
        reference.image_size = {240, 160};
        reference.intrinsics = k;
        reference.valid.assign(12, 1);
        reference.descriptors = cv::Mat::ones(12, 4, CV_32FC1);

        superpoint.specifications = {{"image", {1, 1, 160, 240}}, {"keypoint_threshold", {1, 1}}};
        superpoint.output = {{"kpts", {{1, 12, 2}, {}}},
                            {"descps", {{1, 12, 4}, std::vector<float>(48, 1)}},
                            {"mask", {{1, 12}, std::vector<float>(12, 1)}}};
        lightglue.specifications = {
            {"kpts0", {1, 12, 2}}, {"kpts1", {1, 12, 2}},
            {"desc0", {1, 12, 4}}, {"desc1", {1, 12, 4}},
            {"mask0", {1, 12, 1}}, {"mask1", {1, 12, 1}},
            {"img_shape0", {2}}, {"img_shape1", {2}}, {"threshold", {1, 1}},
        };
        lightglue.output = {{"match_indices", {{1, 12}, {}}},
                           {"score", {{1, 12}, std::vector<float>(12, 0.9F)}}};
        for (int i = 0; i < 12; ++i) {
            const int u = 40 + (i % 4) * 40;
            const int v = 40 + (i / 4) * 40;
            const float z = 2.0F + (i % 5) * 0.25F;
            frame.depth_meters.at<float>(v, u) = z;
            frame.depth_valid_mask.at<std::uint8_t>(v, u) = 255;
            superpoint.output.at("kpts").values.push_back(static_cast<float>(u));
            superpoint.output.at("kpts").values.push_back(static_cast<float>(v));
            // The reference camera sees current points translated by +0.12 m in X.
            reference.keypoints.emplace_back(static_cast<float>(u + 120 * 0.12 / z),
                                              static_cast<float>(v));
            lightglue.output.at("match_indices").values.push_back(static_cast<float>(i));
        }
    }
};

void initialization_and_relative_pose() {
    Fixture fixture;
    FeatureExtractor extractor(fixture.superpoint);
    FeatureMatcher matcher(fixture.lightglue);
    VisualFrontend frontend(extractor, matcher);
    const auto initial = frontend.process(fixture.frame);
    CHECK(initial.status == VisualStatus::FeaturesOnly);
    CHECK(initial.current_features && !initial.reference_frame_id && !initial.geometry);
    CHECK(initial.current_features->frame_id == fixture.frame.id);
    CHECK(initial.matches.empty() && fixture.lightglue.calls == 0);
    const auto result = frontend.process(fixture.frame, &fixture.reference);
    CHECK(result.status == VisualStatus::Ready);
    CHECK(result.reference_frame_id == fixture.reference.frame_id);
    CHECK(result.current_features && result.geometry && result.geometry->T_reference_current);
    CHECK(result.matches.size() == 12 && result.geometry->inlier_matches.size() == 12);
    const auto& transform = *result.geometry->T_reference_current;
    CHECK(std::abs(transform(0, 3) - 0.12) < 1e-4);
    CHECK(std::abs(transform(1, 3)) < 1e-4 && std::abs(transform(2, 3)) < 1e-4);
    CHECK(fixture.reference.frame_id == 3 && fixture.reference.timestamp_ns == 100);
    CHECK(fixture.frame.imu.size() == 2 && fixture.frame.imu_start_ns == 100);
    CHECK(fixture.frame.imu_end_ns == 200 && fixture.frame.imu[1].timestamp_ns == 200);
    CHECK(fixture.frame.imu[0].acceleration_mps2[2] == 9.8);
    CHECK(fixture.frame.imu[1].angular_velocity_radps[2] == 0.04);
}

void rejection_keeps_reference_and_allows_retry() {
    Fixture fixture;
    FeatureExtractor extractor(fixture.superpoint);
    FeatureMatcher matcher(fixture.lightglue);
    VisualFrontend frontend(extractor, matcher);
    const auto valid_mask = fixture.frame.depth_valid_mask.clone();
    const auto reference_points = fixture.reference.keypoints;
    fixture.frame.depth_valid_mask.setTo(0);
    auto result = frontend.process(fixture.frame, &fixture.reference);
    CHECK(result.status == VisualStatus::GeometryRejected);
    CHECK(result.current_features && result.geometry && !result.geometry->T_reference_current);
    CHECK(result.geometry->inlier_matches.empty());
    CHECK(result.matches.size() == 12);
    CHECK(fixture.reference.keypoints == reference_points);
    fixture.frame.depth_valid_mask = valid_mask;
    result = frontend.process(fixture.frame, &fixture.reference);
    CHECK(result.status == VisualStatus::Ready);
    CHECK(result.reference_frame_id == 3);
    CHECK(fixture.reference.keypoints == reference_points);
}

void invalid_input_is_rejected_before_inference() {
    Fixture fixture;
    FeatureExtractor extractor(fixture.superpoint);
    FeatureMatcher matcher(fixture.lightglue);
    VisualFrontend frontend(extractor, matcher);
    const auto valid_mask = fixture.frame.depth_valid_mask;
    fixture.frame.depth_valid_mask = cv::Mat::ones(80, 120, CV_8UC1);
    CHECK(frontend.process(fixture.frame, &fixture.reference).status == VisualStatus::InvalidInput);
    fixture.frame.depth_valid_mask = valid_mask;
    fixture.frame.calibration.width = 120;
    CHECK(frontend.process(fixture.frame).status == VisualStatus::InvalidInput);
    fixture.frame.calibration.width = 240;
    fixture.reference.timestamp_ns = fixture.frame.timestamp_ns;
    CHECK(frontend.process(fixture.frame, &fixture.reference).status == VisualStatus::InvalidInput);
    fixture.reference.timestamp_ns = 100;
    fixture.reference.frame_id = fixture.frame.id;
    CHECK(frontend.process(fixture.frame, &fixture.reference).status == VisualStatus::InvalidInput);
    fixture.reference.frame_id = 3;
    fixture.reference.valid.pop_back();
    CHECK(frontend.process(fixture.frame, &fixture.reference).status == VisualStatus::InvalidInput);
    CHECK(fixture.superpoint.calls == 0 && fixture.lightglue.calls == 0);
}

void inference_failures_stay_distinct() {
    Fixture fixture;
    FeatureExtractor extractor(fixture.superpoint);
    FeatureMatcher matcher(fixture.lightglue);
    VisualFrontend frontend(extractor, matcher);
    fixture.superpoint.fail = true;
    auto result = frontend.process(fixture.frame, &fixture.reference);
    CHECK(result.status == VisualStatus::ExtractionFailed);
    CHECK(!result.current_features && !result.geometry && !result.detail.empty());
    CHECK(fixture.lightglue.calls == 0);
    fixture.superpoint.fail = false;
    fixture.lightglue.fail = true;
    result = frontend.process(fixture.frame, &fixture.reference);
    CHECK(result.status == VisualStatus::MatchingFailed);
    CHECK(result.current_features && !result.geometry && !result.detail.empty());
    fixture.lightglue.fail = false;
    CHECK(frontend.process(fixture.frame, &fixture.reference).status == VisualStatus::Ready);
}

}  // namespace

int main() {
    const std::vector<std::pair<const char*, std::function<void()>>> tests{
        {"initialization and relative-pose pipeline", initialization_and_relative_pose},
        {"geometry failure preserves explicit reference", rejection_keeps_reference_and_allows_retry},
        {"invalid prepared frames and references", invalid_input_is_rejected_before_inference},
        {"inference failures preserve stage identity", inference_failures_stay_distinct},
    };
    try {
        for (const auto& test : tests) {
            test.second();
            std::cout << "PASS " << test.first << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
