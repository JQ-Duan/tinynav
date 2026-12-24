// Offline ranking. Text tokenizer output is consumed only by this executable.
#include "semantics/semantic.hpp"
#ifdef TINYNAV_TENSORRT
#include "infrastructure/inference/tensorrt_session.hpp"
#endif

#include <charconv>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
template<typename T>
std::vector<T> read_vector() {
    std::vector<T> values;
    T value;
    while (std::cin >> std::ws && !std::cin.eof()) {
        if (!(std::cin >> value)) throw std::invalid_argument("Invalid query data");
        values.push_back(value);
    }
    if (values.empty()) throw std::invalid_argument("Empty query");
    return values;
}

tinynav::semantics::Embedding text(const std::string& engine) {
#ifdef TINYNAV_TENSORRT
    int pad;
    if (!(std::cin >> pad)) throw std::invalid_argument("Expected pad id and token ids");
    auto ids = read_vector<int>();
    tinynav::infrastructure::TensorRtSession session(engine);
    return tinynav::semantics::encode_text(session, ids, pad);
#else
    (void)engine;
    throw std::runtime_error("Text engine requires a TensorRT build");
#endif
}
}  // namespace

int main(int argc, char** argv) {
    using namespace tinynav;
    try {
        if (argc != 3 && argc != 4)
            throw std::invalid_argument("Usage: tinynav_semantic_query MAP_DIR TOP_K [TEXT_PLAN]");
        const std::string count = argv[2];
        std::size_t k{};
        const auto end = count.data() + count.size();
        const auto parsed = std::from_chars(count.data(), end, k);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !k)
            throw std::invalid_argument("TOP_K must be positive");
        maps::MapStore db(std::filesystem::path(argv[1]) / "map.sqlite3");
        auto stamps = db.stamps(maps::Scope::Frame, "pose");
        if (stamps.empty()) throw std::runtime_error("Map contains no keyframes");
        auto index = semantics::load(db, stamps);
        auto query = argc == 4 ? text(argv[3]) : read_vector<float>();
        auto matches = semantics::rank(query, index, k);
        for (const auto& [stamp, score] : matches)
            std::cout << stamp << '\t' << std::setprecision(9) << score << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
