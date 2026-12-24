#include "semantics/semantic.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace tinynav::semantics {
namespace {
using infrastructure::InferenceSession;
using infrastructure::TensorMap;

Embedding infer(InferenceSession& session, const TensorMap& inputs) {
    auto output = session.run(inputs);
    if (output.size() != 1)
        throw std::invalid_argument("Expected a single SigLIP embedding output");
    auto& tensor = output.begin()->second;
    infrastructure::validate_tensor(tensor);
    return normalize(std::move(tensor.values));
}

float token(int id) {
    if (id < 0 || id > (1 << std::numeric_limits<float>::digits))
        throw std::invalid_argument("Invalid or inexact token id");
    return static_cast<float>(id);
}
}  // namespace

Embedding normalize(Embedding embedding) {
    const float norm = std::sqrt(std::inner_product(embedding.begin(), embedding.end(),
                                                   embedding.begin(), 0.f));
    if (!std::isfinite(norm) || norm <= 0.f)
        throw std::invalid_argument("Embedding norm must be finite and positive");
    for (float& v : embedding) v /= norm;
    return embedding;
}

Embedding encode_image(InferenceSession& session, const cv::Mat& bgr) {
    auto specs = session.inputs();
    if (specs.size() != 1) throw std::invalid_argument("Expected one SigLIP image input");
    const auto& spec = specs.front();
    const auto& shape = spec.shape;
    if (shape.size() != 4 || shape[0] != 1 || shape[1] != 3 ||
        shape[2] > std::numeric_limits<int>::max() || shape[3] > std::numeric_limits<int>::max())
        throw std::invalid_argument("Expected SigLIP image input [1,3,H,W]");
    const auto count = infrastructure::tensor_element_count(shape);
    if (bgr.empty() || bgr.dims != 2 ||
        (bgr.channels() != 1 && bgr.channels() != 3 && bgr.channels() != 4) ||
        (bgr.depth() != CV_8U && bgr.depth() != CV_16U && bgr.depth() != CV_32F))
        throw std::invalid_argument("Expected a grayscale, BGR or BGRA image");

    cv::Mat rgb, resized, pixels;
    cv::cvtColor(bgr, rgb, bgr.channels() == 1 ? cv::COLOR_GRAY2RGB : cv::COLOR_BGR2RGB);
    cv::resize(rgb, resized, cv::Size(static_cast<int>(shape[3]), static_cast<int>(shape[2])),
               0, 0, cv::INTER_CUBIC);
    resized.convertTo(pixels, CV_32F);
    TensorMap inputs;
    auto& image = inputs[spec.name];
    image.shape = shape;
    image.values.resize(count);
    for (int y = 0; y < pixels.rows; ++y) {
        const auto* row = pixels.ptr<cv::Vec3f>(y);
        for (int x = 0; x < pixels.cols; ++x)
            for (int c = 0; c < 3; ++c) {
                const auto index = (std::size_t(c) * pixels.rows + y) * pixels.cols + x;
                image.values[index] = (row[x][c] / 255.f - .5f) / .5f;
            }
    }
    return infer(session, inputs);
}

Embedding encode_text(InferenceSession& session, const std::vector<int>& ids, int pad_id) {
    const auto specs = session.inputs();
    if (specs.empty() || specs.size() > 2) throw std::invalid_argument("Invalid SigLIP text inputs");
    TensorMap inputs;
    for (const auto& spec : specs) {
        if (spec.shape.size() != 2 || spec.shape[0] != 1 || spec.shape != specs.front().shape)
            throw std::invalid_argument("Expected SigLIP token input [1,length]");
        const bool mask = spec.name == "attention_mask";
        if (inputs.count(spec.name) || (specs.size() > 1 && !mask && spec.name != "input_ids"))
            throw std::invalid_argument("Unknown or repeated SigLIP text input");
        const auto n = infrastructure::tensor_element_count(spec.shape);
        auto& batch = inputs[spec.name];
        batch.shape = spec.shape;
        batch.values.assign(n, mask ? 0.f : token(pad_id));
        for (std::size_t i = 0; i < std::min(n, ids.size()); ++i)
            batch.values[i] = mask ? 1.f : token(ids[i]);
    }
    return infer(session, inputs);
}

Index load(const maps::MapStore& db, const std::vector<std::int64_t>& timestamps) {
    Index index{timestamps, {}};
    index.embeddings.reserve(timestamps.size());
    for (const auto stamp : timestamps) {
        auto array = db.get(maps::Scope::Frame, stamp, "semantic_embedding");
        if (!array || (array->dtype != "<f4" && array->dtype != "<f2" && array->dtype != "<f8"))
            throw std::invalid_argument("Missing or non-floating semantic embedding for " +
                                        std::to_string(stamp));
        cv::Mat values;
        array->to_mat().convertTo(values, CV_32F);
        if (values.empty() || (!index.embeddings.empty() &&
                               index.embeddings.front().size() != values.total()))
            throw std::invalid_argument("Inconsistent semantic embedding dimensions");
        const auto* start = values.ptr<float>();
        index.embeddings.push_back(normalize(Embedding(start, start + values.total())));
    }
    return index;
}

Matches rank(const Embedding& query, const Index& index, std::size_t top_k) {
    if (top_k == 0 || index.embeddings.size() != index.timestamps.size())
        throw std::invalid_argument("Invalid top_k or timestamp count");
    auto unit = normalize(query);
    std::vector<std::pair<float, std::size_t>> scores;
    scores.reserve(index.timestamps.size());
    for (std::size_t i = 0; i < index.embeddings.size(); ++i) {
        const auto& embedding = index.embeddings[i];
        if (embedding.size() != unit.size())
            throw std::invalid_argument("Query and map embedding dimensions differ");
        float score = std::inner_product(unit.begin(), unit.end(), embedding.begin(), 0.f);
        if (!std::isfinite(score)) throw std::invalid_argument("Invalid similarity");
        scores.emplace_back(score, i);
    }
    // Reverse index gives deterministic tie ordering, as in argsort()[::-1].
    const auto count = std::min(top_k, scores.size());
    std::partial_sort(scores.begin(), scores.begin() + count, scores.end(), std::greater<>{});
    Matches matches;
    matches.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        matches.emplace_back(index.timestamps[scores[i].second], scores[i].first);
    return matches;
}
}  // namespace tinynav::semantics
