#include "frontend/features/feature_extractor.hpp"
#include "frontend/features/feature_matcher.hpp"
#include "infrastructure/inference/tensorrt_session.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

std::size_t valid_count(const tinynav::frontend::FeatureSet& features) {
    return static_cast<std::size_t>(std::count_if(
        features.valid.begin(), features.valid.end(), [](auto value) { return value != 0; }));
}

}  // namespace

// Explicit smoke test for a device with compatible engines and a textured
// image. No fake inference backend or model substitution is used here.
int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: tensorrt_feature_smoke superpoint.plan lightglue.plan left_image\n";
        return 2;
    }
    try {
        const cv::Mat image = cv::imread(argv[3], cv::IMREAD_GRAYSCALE);
        if (image.empty()) throw std::runtime_error("Cannot read input image: " + std::string(argv[3]));

        tinynav::infrastructure::TensorRtSession superpoint(argv[1]);
        tinynav::infrastructure::TensorRtSession lightglue(argv[2]);
        tinynav::frontend::FeatureExtractor extractor(superpoint);
        tinynav::frontend::FeatureMatcher matcher(lightglue);

        // Extraction/matching only need dimensions, not calibrated geometry.
        // Identity is a placeholder metadata matrix; no pose is estimated.
        const auto intrinsics = cv::Matx33d::eye();
        auto first = extractor.extract(image, 1, 1, intrinsics);
        auto second = extractor.extract(image, 2, 2, intrinsics);
        if (first.status != tinynav::frontend::FeatureStatus::Ready || !first.features) {
            throw std::runtime_error("First SuperPoint inference failed: " + first.detail);
        }
        if (second.status != tinynav::frontend::FeatureStatus::Ready || !second.features) {
            throw std::runtime_error("Second SuperPoint inference failed: " + second.detail);
        }
        tinynav::frontend::validate_features(*first.features);
        tinynav::frontend::validate_features(*second.features);
        const auto first_count = valid_count(*first.features);
        const auto second_count = valid_count(*second.features);
        if (first_count == 0 || second_count == 0) {
            throw std::runtime_error("SuperPoint returned no valid features; use a textured image and check the engine");
        }

        const auto matching = matcher.match(*first.features, *second.features);
        if (matching.status != tinynav::frontend::FeatureStatus::Ready) {
            throw std::runtime_error("LightGlue inference failed: " + matching.detail);
        }
        if (matching.matches.empty()) throw std::runtime_error("LightGlue returned no self-image matches");
        for (const auto& match : matching.matches) {
            if (match.reference_index >= first.features->keypoints.size() ||
                match.current_index >= second.features->keypoints.size() ||
                !first.features->valid[match.reference_index] ||
                !second.features->valid[match.current_index] ||
                !std::isfinite(match.score) || match.score < 0 || match.score > 1) {
                throw std::runtime_error("LightGlue returned an invalid accepted match");
            }
        }
        std::cout << "SuperPoint valid features: " << first_count << ", " << second_count
                  << "; LightGlue self-image matches: " << matching.matches.size() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "TensorRT feature smoke test failed: " << error.what() << '\n';
        return 1;
    }
}
