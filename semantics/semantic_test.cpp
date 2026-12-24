#include "semantics/semantic.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace tinynav;
using namespace semantics;
using namespace infrastructure;

void check(bool valid, const char* what) {
    if (!valid) throw std::runtime_error(what);
}

template<class F>
void rejects(F operation) {
    try { operation(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected invalid_argument");
}

class FakeSession final : public InferenceSession {
public:
    std::vector<TensorSpec> specs;
    TensorMap seen;
    TensorMap result{{"projected", {{1,2}, {3.f,4.f}}}};
    std::vector<TensorSpec> inputs() const override { return specs; }
    TensorMap run(const TensorMap& inputs) override {
        seen = inputs;
        return result;
    }
};

void test_image() {
    FakeSession model;
    model.specs = {{"image", {1,3,2,3}}};
    cv::Mat src = cv::Mat::zeros(4,5,CV_8UC3);
    auto roi = src(cv::Rect(1,1,2,2));
    roi.at<cv::Vec3b>(0,0) = {1,2,3};
    roi.at<cv::Vec3b>(0,1) = {4,5,6};
    roi.at<cv::Vec3b>(1,0) = {112,112,112};
    roi.at<cv::Vec3b>(1,1) = {250,240,230};
    const auto unit = encode_image(model, roi);
    check(unit == Embedding{.6f,.8f}, "Image embedding normalization");
    const auto& tensor = model.seen.at("image");
    check(tensor.shape == model.specs[0].shape, "NCHW shape");
    // Python SigLIPImageTRT preprocessing with cv2.INTER_CUBIC on this BGR crop.
    const Embedding expected{3,4,6,102,171,240, 2,4,5,101,176,251, 1,2,4,100,181,255};
    check(tensor.values.size() == expected.size(), "NCHW length");
    for (std::size_t i = 0; i < expected.size(); ++i)
        check(std::abs(tensor.values[i] - (expected[i] / 255.f - .5f) / .5f) < 1e-6f,
              "NCHW channel or normalization mismatch");

    model.specs = {{"image", {1,3,1,1}}};
    encode_image(model, cv::Mat(1, 1, CV_8U, cv::Scalar(255)));
    check(model.seen.at("image").values == Embedding{1,1,1}, "Grayscale conversion");
    encode_image(model, cv::Mat(1, 1, CV_8UC4, cv::Scalar(255,0,0,55)));
    check(model.seen.at("image").values == Embedding{-1,-1,1}, "BGRA conversion");
    rejects([&] { encode_image(model, {}); });
    rejects([&] { encode_image(model, cv::Mat(1,1,CV_8UC2)); });
    model.result.begin()->second.values.clear();
    rejects([&] { encode_image(model, roi); });
    model.result.clear();
    rejects([&] { encode_image(model, roi); });
    model.specs = {{"image",{1,1,2,3}}};
    rejects([&] { encode_image(model, roi); });
}

void test_text() {
    FakeSession model;
    model.specs = {{"attention_mask",{1,5}},{"input_ids",{1,5}}};
    auto text = encode_text(model, {11, 100, 1}, 42);
    check(text == Embedding{.6f,.8f}, "Text output normalization");
    check(model.seen.at("input_ids").values == Embedding{11,100,1,42,42}, "Token padding");
    check(model.seen.at("attention_mask").values == Embedding{1,1,1,0,0}, "Attention mask");
    encode_text(model, {1,2,3,4,5,6});
    check(model.seen.at("input_ids").values == Embedding{1,2,3,4,5}, "Truncation");
    check(model.seen.at("attention_mask").values == Embedding{1,1,1,1,1}, "Truncated mask");
    model.specs = {{"tokens",{1,3}}};
    encode_text(model, {500});
    check(model.seen.at("tokens").values == Embedding{500,0,0}, "Single text input");
    rejects([&] { encode_text(model, {-1}); });
    rejects([&] { encode_text(model, {16777217}); });
    model.specs.push_back({"wrong",{1,3}});
    rejects([&] { encode_text(model, {1}); });
}

void test_rank() {
    rejects([] { normalize({0,0}); });
    rejects([] { normalize({std::numeric_limits<float>::infinity()}); });
    rejects([] { normalize({std::numeric_limits<float>::quiet_NaN()}); });
    Index index{{10,20,30}, {{1,0},{0,1},{.8f,.6f}}};
    check(rank({7,0}, index, 2) == Matches{{10,1.f},{30,.8f}}, "Top two");
    check(rank({0,1}, index).size() == 3, "Top k larger than index");
    check(rank({1,0}, {}).empty(), "Empty index");
    rejects([&] { rank({1,0}, index, 0); });
    rejects([&] { rank({1}, index); });
    index.timestamps.pop_back();
    rejects([&] { rank({1,0}, index); });
}

void test_storage() {
    namespace fs = std::filesystem;
    using namespace maps;
    auto path = (fs::temp_directory_path() / "semantic-test-XXXXXX").string();
    if (!::mkdtemp(path.data())) throw std::runtime_error("Cannot create test directory");
    struct Cleanup {
        fs::path path;
        ~Cleanup() { fs::remove_all(path); }
    } cleanup{path};
    MapStore db(cleanup.path / "map.sqlite3", OpenMode::Create);
    cv::Mat a = (cv::Mat_<float>(1,2) << 3,4);
    cv::Mat b = (cv::Mat_<double>(2,1) << -1,0);
    cv::Mat half;
    b.convertTo(half, CV_16F);
    db.write(Scope::Frame, 42, {{"semantic_embedding",Array::from_mat(a)}});
    db.write(Scope::Frame, 2, {{"semantic_embedding",Array::from_mat(b)}});
    db.write(Scope::Frame, 3, {{"semantic_embedding",Array::from_mat(half)}});
    auto index = load(db, {42,2,3});
    check(index.embeddings[0] == Embedding{.6f,.8f}, "Database normalization");
    check(rank({1,0}, index) == Matches{{42,.6f},{3,-1},{2,-1}}, "Ranking and tie order");
    rejects([&] { load(db, {42,10}); });
    db.write(Scope::Frame, 11, {{"semantic_embedding",Array::from_mat(cv::Mat::ones(3,1,CV_32F))}});
    rejects([&] { load(db, {42,11}); });
}
}  // namespace

int main() {
    try {
        test_image();
        test_text();
        test_rank();
        test_storage();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
