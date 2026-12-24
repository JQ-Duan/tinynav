#include "mapping/detail.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

namespace tinynav::mapping::detail {
namespace {

void unit_rows(cv::Mat& matrix) {
    if (matrix.empty() || matrix.type() != CV_32F || matrix.dims != 2 || !cv::checkRange(matrix))
        throw std::invalid_argument("Expected finite float32 descriptors");
    for (int i = 0; i < matrix.rows; ++i) {
        cv::Mat row = matrix.row(i);
        row *= 1.0 / std::max(cv::norm(row), 1e-8);
    }
}

Appearance cpu_patches(const cv::Mat& gray) {
    // Offline CPU mode has its own index (64 columns, not DINO's 768).
    // Contrast-normalized 8x8 patches retain the local texture. Their ordered
    // means are a coarse 16x16 image fingerprint for loop proposals.
    cv::Mat image;
    cv::resize(gray, image, {128, 128}, 0, 0, cv::INTER_AREA);
    image.convertTo(image, CV_32F);
    Appearance result{cv::Mat(1, 256, CV_32F), cv::Mat(256, 64, CV_32F)};
    for (int i = 0; i < 256; ++i) {
        const auto patch = image(cv::Rect(i % 16 * 8, i / 16 * 8, 8, 8));
        auto destination = result.tokens.row(i).reshape(1, 8);
        const auto mean = cv::mean(patch);
        result.embedding.at<float>(0, i) = static_cast<float>(mean[0]);
        cv::subtract(patch, mean, destination);
    }
    result.embedding -= cv::mean(result.embedding);
    return result;
}

Appearance dino_patches(const cv::Mat& gray, infrastructure::InferenceSession& session) {
    const auto inputs = session.inputs();
    if (inputs.size() != 1 || inputs.front().shape != std::vector<std::int64_t>{1,3,224,224})
        throw std::invalid_argument("Expected DINOv2 base input 1x3x224x224");
    cv::Mat image;
    cv::resize(gray, image, {224, 224}, 0, 0, cv::INTER_CUBIC);
    constexpr double mean[] = {0.485, 0.456, 0.406};
    constexpr double stddev[] = {0.229, 0.224, 0.225};
    infrastructure::TensorMap feed;
    auto& input = feed[inputs.front().name];
    input.shape = inputs.front().shape;
    input.values.reserve(3 * image.total());
    for (int c = 0; c < 3; ++c)
        for (auto pixel : cv::Mat_<std::uint8_t>(image))
            input.values.push_back(static_cast<float>((pixel / 255.0F - mean[c]) / stddev[c]));

    auto outputs = session.run(feed);
    auto& hidden = outputs.at("last_hidden_state");
    infrastructure::validate_tensor(hidden);
    if (hidden.shape != std::vector<std::int64_t>{1,257,768})
        throw std::runtime_error("Unexpected DINOv2 last_hidden_state, expected 1x257x768");
    const cv::Mat matrix(257, 768, CV_32F, hidden.values.data());
    return {matrix.row(0).clone(), matrix.rowRange(1, 257).clone()};
}

cv::Mat assign(const cv::Mat& batch, const cv::Mat& centres) {
    cv::Mat distances, labels;
    cv::batchDistance(batch, centres, distances, CV_32F, labels, cv::NORM_L2SQR, 1);
    return labels;
}

}  // namespace

Appearance describe(const cv::Mat& gray, infrastructure::InferenceSession* session) {
    if (gray.empty() || gray.type() != CV_8UC1 || gray.dims != 2)
        throw std::invalid_argument("Expected a mono8 keyframe image");
    auto result = session ? dino_patches(gray, *session) : cpu_patches(gray);
    unit_rows(result.tokens);
    unit_rows(result.embedding);
    return result;
}

cv::Mat vocabulary(const maps::MapStore& db, const Stamps& stamps) {
    // Match the streaming online k-means rule: frozen batch assignments,
    // running cluster means, and normalization only after the final pass.
    constexpr int k = 32, batch_size = 1024;
    std::mt19937 seed(42);
    std::uint64_t counts[k]{};
    cv::Mat centres;
    auto apply = [&](const cv::Mat& batch) {
        if (centres.empty()) {
            if (batch.rows < k) throw std::invalid_argument("Not enough training patches");
            std::vector<int> indices(batch.rows);
            std::iota(indices.begin(), indices.end(), 0);
            std::shuffle(indices.begin(), indices.end(), seed);
            for (int i = 0; i < k; ++i) centres.push_back(batch.row(indices[i]));
        }
        const cv::Mat labels = assign(batch, centres);
        for (int i = 0; i < batch.rows; ++i) {
            const int label = labels.at<int>(i, 0);
            const float rate = 1.0F / ++counts[label];
            float* centre = centres.ptr<float>(label);
            const float* token = batch.ptr<float>(i);
            for (int j = 0; j < centres.cols; ++j)
                centre[j] = (1.0F - rate) * centre[j] + rate * token[j];
        }
    };

    auto order = stamps;
    for (int pass = 0; pass < 5; ++pass) {
        std::shuffle(order.begin(), order.end(), seed);
        cv::Mat batch;
        for (const auto stamp : order) {
            auto tokens = db.read(maps::Scope::Frame, stamp, {"patch_tokens"}).at("patch_tokens").to_mat();
            unit_rows(tokens);
            batch.push_back(tokens);
            if (batch.rows >= batch_size) {
                apply(batch.rowRange(0, batch_size));
                batch = batch.rowRange(batch_size, batch.rows).clone();
            }
        }
        if (!batch.empty()) apply(batch);
    }
    unit_rows(centres);
    return centres;
}

cv::Mat vlad(const cv::Mat& tokens, const cv::Mat& centres) {
    if (centres.dims != 2 || centres.cols != tokens.cols || centres.type() != CV_32F ||
        !cv::checkRange(centres))
        throw std::invalid_argument("VLAD vocabulary does not match this image encoder");
    cv::Mat unit = tokens.clone();
    unit_rows(unit);
    const auto labels = assign(unit, centres);
    cv::Mat residuals = cv::Mat::zeros(centres.size(), CV_32F);
    for (int i = 0; i < unit.rows; ++i) {
        const int label = labels.at<int>(i, 0);
        residuals.row(label) += unit.row(i) - centres.row(label);
    }
    unit_rows(residuals);
    cv::Mat flat = residuals.reshape(1, 1);
    unit_rows(flat);
    return flat;
}

}  // namespace tinynav::mapping::detail
