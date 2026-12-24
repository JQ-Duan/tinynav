#pragma once

#include "infrastructure/inference/inference_session.hpp"
#include "maps/map_store.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace tinynav::semantics {
using Embedding = std::vector<float>;
using Matches = std::vector<std::pair<std::int64_t, float>>;

Embedding normalize(Embedding embedding);

// Unit vectors, suitable for storage in frame/semantic_embedding or cosine queries.
Embedding encode_image(infrastructure::InferenceSession& session, const cv::Mat& bgr);
// The offline language tool passes tokenizer.encode(text).ids, including special tokens.
Embedding encode_text(infrastructure::InferenceSession& session, const std::vector<int>& ids,
                      int pad_id = 0);

struct Index {
    std::vector<std::int64_t> timestamps;
    std::vector<Embedding> embeddings;  // One unit vector per timestamp.
};

// Fail if a requested frame lacks an embedding. Keep the requested order.
Index load(const maps::MapStore& db, const std::vector<std::int64_t>& timestamps);
Matches rank(const Embedding& query, const Index& index, std::size_t top_k = 5);
}  // namespace tinynav::semantics
