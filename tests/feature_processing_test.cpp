#include "frontend/features/feature_extractor.hpp"
#include "frontend/features/feature_matcher.hpp"

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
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

bool near(double actual, double expected, double tolerance = 1e-6) {
    return std::abs(actual - expected) <= tolerance;
}

template <typename F>
void rejects(F operation) {
    bool rejected = false;
    try { operation(); } catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected);
}

// This exercises adapter contracts, not the learned model's inference quality.
class FakeSession final : public InferenceSession {
public:
    std::vector<TensorSpec> specifications;
    TensorMap output;
    TensorMap last_input;
    std::function<void(const TensorMap&)> inspect;
    bool fail{};
    int calls{};

    std::vector<TensorSpec> inputs() const override { return specifications; }
    TensorMap run(const TensorMap& input) override {
        ++calls;
        last_input = input;
        if (fail) throw std::runtime_error("synthetic inference failure");
        if (inspect) inspect(input);
        return output;
    }
};

cv::Matx33d intrinsics() { return {80, 0, 20, 0, 90, 15, 0, 0, 1}; }

FakeSession superpoint() {
    FakeSession session;
    session.specifications = {{"image", {1, 1, 3, 4}}, {"keypoint_threshold", {1, 1}}};
    session.output = {
        {"kpts", {{1, 3, 2}, {0, 0, 2, 1, 3, 2}}},
        {"descps", {{1, 3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}}},
        {"mask", {{1, 3}, {1, 1, 1}}},
    };
    return session;
}

FeatureSet features(std::size_t count, cv::Size size = {60, 30}) {
    FeatureSet result;
    result.frame_id = 31;
    result.timestamp_ns = 900;
    result.image_size = size;
    result.intrinsics = intrinsics();
    result.valid.assign(count, 1);
    if (count != 0) result.descriptors = cv::Mat(static_cast<int>(count), 4, CV_32FC1);
    for (std::size_t i = 0; i < count; ++i) {
        result.keypoints.emplace_back(3.0F + static_cast<float>(i), 4.0F);
        for (int j = 0; j < 4; ++j) {
            result.descriptors.at<float>(static_cast<int>(i), j) = static_cast<float>(4 * i + j);
        }
    }
    return result;
}

FakeSession lightglue() {
    FakeSession session;
    session.specifications = {
        {"kpts0", {1, 4, 2}}, {"kpts1", {1, 5, 2}},
        {"desc0", {1, 4, 4}}, {"desc1", {1, 5, 4}},
        {"mask0", {1, 4, 1}}, {"mask1", {1, 5}},
        {"img_shape0", {2}}, {"img_shape1", {1, 2}}, {"threshold", {1, 1}},
    };
    session.output = {
        {"match_indices", {{1, 4}, {4, -1, 1, 0}}},
        {"score", {{1, 4}, {0.8F, 0, 0.9F, 0.6F}}},
    };
    return session;
}

void extraction_coordinates_and_pixels() {
    auto session = superpoint();
    FeatureExtractor extractor(session, {0.0125F});
    cv::Mat padded(8, 16, CV_8UC1, cv::Scalar(7));
    cv::Mat image = padded(cv::Rect(2, 1, 12, 6));
    image.setTo(173);
    CHECK(!image.isContinuous());
    auto result = extractor.extract(image, 42, 123456, intrinsics());
    CHECK(result.status == FeatureStatus::Ready);
    CHECK(session.calls == 1);
    CHECK(session.last_input.at("image").shape == (std::vector<std::int64_t>{1, 1, 3, 4}));
    for (float value : session.last_input.at("image").values) CHECK(value == 173.0F);
    CHECK(near(session.last_input.at("keypoint_threshold").values.at(0), 0.0125));
    CHECK(result.features->frame_id == 42 && result.features->timestamp_ns == 123456);
    CHECK(result.features->image_size == cv::Size(12, 6));
    CHECK(result.features->intrinsics == intrinsics());
    // Horizontal scaling is 3, vertical scaling is 2, with pixel-center offsets.
    CHECK(near(result.features->keypoints[0].x, 1.0));
    CHECK(near(result.features->keypoints[0].y, 0.5));
    CHECK(near(result.features->keypoints[1].x, 7.0));
    CHECK(near(result.features->keypoints[1].y, 2.5));
    CHECK(result.features->descriptors.at<float>(1, 3) == 8);
    session.output.at("descps").values[7] = 99;
    auto second = extractor.extract(image, 43, 123457, intrinsics());
    CHECK(second.status == FeatureStatus::Ready);
    CHECK(second.features->descriptors.at<float>(1, 3) == 99);
    CHECK(result.features->descriptors.at<float>(1, 3) == 8);
    second.features->descriptors.setTo(0);
    CHECK(result.features->descriptors.at<float>(1, 3) == 8);
}

void extraction_transposed_and_padding() {
    auto session = superpoint();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    session.output.at("kpts") = {{1, 2, 3}, {0, nan, 2, 0, nan, 1}};
    session.output.at("mask") = {{1, 3, 1}, {1, 0, 1}};
    for (int i = 4; i < 8; ++i) session.output.at("descps").values[i] = nan;
    FeatureExtractor extractor(session);
    auto result = extractor.extract(cv::Mat(6, 12, CV_8UC1, cv::Scalar(1)), 1, 2, intrinsics());
    CHECK(result.status == FeatureStatus::Ready);
    CHECK(result.features->keypoints.size() == 3);
    CHECK(result.features->valid == (std::vector<std::uint8_t>{1, 0, 1}));
    CHECK(near(result.features->keypoints[2].x, 7.0));
    CHECK(near(result.features->keypoints[2].y, 2.5));
    CHECK(result.features->descriptors.at<float>(2, 0) == 9);
    for (int j = 0; j < 4; ++j) CHECK(result.features->descriptors.at<float>(1, j) == 0);
    // A border point outside the smaller source image must not become a clamped observation.
    session.output.at("kpts") = {{1, 3, 2}, {0, 0, 1, 1, 2, 1}};
    session.output.at("mask") = {{1, 3}, {1, 0, 1}};
    result = extractor.extract(cv::Mat(2, 2, CV_8UC1, cv::Scalar(1)), 2, 3, intrinsics());
    CHECK(result.status == FeatureStatus::Ready);
    CHECK(result.features->valid[0] == 0 && result.features->valid[2] == 1);
}

void extraction_errors() {
    auto session = superpoint();
    FeatureExtractor extractor(session);
    const cv::Mat image(6, 12, CV_8UC1, cv::Scalar(20));
    auto expect_status = [&](FeatureStatus status) {
        const auto result = extractor.extract(image, 1, 2, intrinsics());
        CHECK(result.status == status);
        CHECK(!result.features);
        CHECK(!result.detail.empty());
    };
    CHECK(extractor.extract(cv::Mat(), 1, 2, intrinsics()).status == FeatureStatus::InvalidInput);
    CHECK(extractor.extract(cv::Mat(6, 12, CV_8UC3), 1, 2, intrinsics()).status == FeatureStatus::InvalidInput);
    auto bad_k = intrinsics(); bad_k(0, 0) = 0;
    CHECK(extractor.extract(image, 1, 2, bad_k).status == FeatureStatus::InvalidInput);
    CHECK(session.calls == 0);
    session.fail = true;
    expect_status(FeatureStatus::InferenceError);
    session.fail = false;
    const auto good = session.output;
    session.output.erase("descps");
    expect_status(FeatureStatus::InvalidModelOutput);
    session.output = good;
    session.output.at("kpts").shape = {1, 2, 2};
    expect_status(FeatureStatus::InvalidModelOutput);
    session.output = good;
    session.output.at("descps").shape = {1, 2, 6};
    expect_status(FeatureStatus::InvalidModelOutput);
    session.output = good;
    session.output.at("mask").values[0] = 0.5F;
    expect_status(FeatureStatus::InvalidModelOutput);
    session.output = good;
    session.output.at("descps").values[0] = std::numeric_limits<float>::infinity();
    expect_status(FeatureStatus::InvalidModelOutput);
    session.output = good;
    session.output.at("kpts").values[0] = std::numeric_limits<float>::quiet_NaN();
    expect_status(FeatureStatus::InvalidModelOutput);
}

void matching_shapes_and_indices() {
    auto session = lightglue();
    FeatureMatcher matcher(session);
    auto reference = features(4);
    auto current = features(5, {90, 50});
    const auto result = matcher.match(reference, current);
    CHECK(result.status == FeatureStatus::Ready && result.matches.size() == 3);
    CHECK(result.matches[0].reference_index == 0 && result.matches[0].current_index == 4);
    CHECK(result.matches[1].reference_index == 2 && result.matches[1].current_index == 1);
    CHECK(result.matches[2].reference_index == 3 && result.matches[2].current_index == 0);
    CHECK(session.last_input.at("img_shape0").values == (std::vector<float>{60, 30}));
    CHECK(session.last_input.at("img_shape1").values == (std::vector<float>{90, 50}));
    CHECK(session.last_input.at("mask0").shape == (std::vector<std::int64_t>{1, 4, 1}));
    CHECK(session.last_input.at("mask1").shape == (std::vector<std::int64_t>{1, 5}));
    CHECK(near(session.last_input.at("threshold").values[0], 0.1));
    CHECK(session.last_input.at("kpts0").values[4] == reference.keypoints[2].x);
}

void matching_padding_duplicate_and_confidence() {
    auto session = lightglue();
    FeatureMatcher matcher(session, {0.5F});
    auto reference = features(4);
    auto current = features(5);
    reference.valid[1] = 0;
    reference.keypoints[1] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()};
    // Exercise non-contiguous descriptor rows, including unusable padded values.
    cv::Mat padded(4, 7, CV_32FC1, cv::Scalar(-99));
    reference.descriptors.copyTo(padded.colRange(1, 5));
    reference.descriptors = padded.colRange(1, 5);
    reference.descriptors.row(1).setTo(std::numeric_limits<float>::quiet_NaN());
    session.output.at("match_indices").values = {4, 3, 4, 0};
    session.output.at("score").values = {0.6F, 0.99F, 0.9F, 0.49F};
    auto result = matcher.match(reference, current);
    CHECK(result.status == FeatureStatus::Ready && result.matches.size() == 1);
    CHECK(result.matches[0].reference_index == 2 && result.matches[0].current_index == 4);
    CHECK(near(result.matches[0].score, 0.9));
    CHECK(session.last_input.at("kpts0").values[2] == 0);
    CHECK(session.last_input.at("kpts0").values[3] == 0);
    for (int i = 4; i < 8; ++i) CHECK(session.last_input.at("desc0").values[i] == 0);
    CHECK(session.last_input.at("desc0").values[11] == 11);
    current.valid[4] = 0;
    result = matcher.match(reference, current);
    CHECK(result.status == FeatureStatus::Ready && result.matches.empty());
}

void matching_invalid_model_output() {
    auto session = lightglue();
    FeatureMatcher matcher(session);
    const auto reference = features(4);
    const auto current = features(5);
    const auto good = session.output;
    auto expect_error = [&] {
        const auto result = matcher.match(reference, current);
        CHECK(result.status == FeatureStatus::InvalidModelOutput);
        CHECK(result.matches.empty() && !result.detail.empty());
    };
    for (float index : {-2.0F, 5.0F, 1.5F, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
        session.output = good;
        session.output.at("match_indices").values[2] = index;
        expect_error();
    }
    for (float score : {-0.1F, 1.1F, std::numeric_limits<float>::quiet_NaN()}) {
        session.output = good;
        session.output.at("score").values[2] = score;
        expect_error();
    }
    session.output = good;
    session.output.at("score").shape = {4, 1};
    expect_error();
    session.output = good;
    session.output.at("match_indices").values.pop_back();
    expect_error();
    session.output = good;
    session.output.erase("score");
    expect_error();
    session.fail = true;
    CHECK(matcher.match(reference, current).status == FeatureStatus::InferenceError);
}

void matching_empty_and_invalid_input() {
    auto session = lightglue();
    FeatureMatcher matcher(session);
    auto reference = features(4);
    auto current = features(5);
    reference.valid.assign(4, 0);
    auto result = matcher.match(reference, current);
    CHECK(result.status == FeatureStatus::Ready && result.matches.empty() && session.calls == 0);
    result = matcher.match(features(0), current);
    CHECK(result.status == FeatureStatus::Ready && result.matches.empty() && session.calls == 0);
    reference = features(4);
    reference.descriptors = cv::Mat(4, 4, CV_8UC1);
    CHECK(matcher.match(reference, current).status == FeatureStatus::InvalidInput);
    reference = features(4);
    reference.descriptors.at<float>(2, 0) = std::numeric_limits<float>::quiet_NaN();
    CHECK(matcher.match(reference, current).status == FeatureStatus::InvalidInput);
    reference = features(4);
    reference.valid.pop_back();
    CHECK(matcher.match(reference, current).status == FeatureStatus::InvalidInput);
    CHECK(matcher.match(features(3), current).status == FeatureStatus::InvalidInput);
    CHECK(session.calls == 0);
}

void invalid_configuration_and_tensor_contract() {
    auto sp = superpoint();
    rejects([&] { FeatureExtractor extractor(sp, {-1}); });
    sp.specifications[0].shape = {1, 3, 3, 4};
    rejects([&] { FeatureExtractor extractor(sp); });
    auto lg = lightglue();
    rejects([&] { FeatureMatcher matcher(lg, {2}); });
    lg.specifications.back().name = "mask0";
    rejects([&] { FeatureMatcher matcher(lg); });
    rejects([] { (void)tensor_element_count({2, -1}); });
    rejects([] { (void)tensor_element_count({std::numeric_limits<std::int64_t>::max(), 4}); });
    rejects([] { validate_tensor({{2, 2}, {1, 2, 3}}); });
}

}  // namespace

int main() {
    const std::vector<std::pair<const char*, std::function<void()>>> tests{
        {"extraction coordinates, pixel range, and ownership", extraction_coordinates_and_pixels},
        {"transposed keypoints and masked padding", extraction_transposed_and_padding},
        {"extraction failure classification", extraction_errors},
        {"LightGlue shapes and index direction", matching_shapes_and_indices},
        {"matching padding, duplicates, and confidence", matching_padding_duplicate_and_confidence},
        {"malformed model matches", matching_invalid_model_output},
        {"empty and invalid feature input", matching_empty_and_invalid_input},
        {"configuration and tensor contracts", invalid_configuration_and_tensor_contract},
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
