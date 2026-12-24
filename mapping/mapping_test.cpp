#include "mapping/detail.hpp"
#include "maps/navigation_map.hpp"
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

using namespace tinynav;
namespace fs = std::filesystem;
void check(bool condition, int line) {
    if (!condition) throw std::runtime_error("Mapping test failure on line " + std::to_string(line));
}
#define REQUIRE(e) check(bool(e), __LINE__)

void graph_test() {
    mapping::detail::Poses initial(3, cv::Matx44d::eye());
    initial[1](0, 3) = 0.6;
    initial[2](0, 3) = 0.3;
    const auto constraints = std::vector<mapping::detail::Edge>{
        {0, 1, initial[1], false},
        {1, 2, initial[1].inv() * initial[2], false},
        {0, 2, initial.front(), true}};
    const auto adjusted = mapping::detail::optimize(initial, constraints, 20);
    REQUIRE(cv::norm(initial.front() - adjusted.front()) < 1e-8);
    REQUIRE(std::abs(adjusted[2](0, 3) - 0.1) < 1e-4);
}


template <typename Callable>
void rejects(Callable f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("Expected mapping rejection");
}

struct Scratch {
    fs::path path;
    Scratch() {
        auto name = (fs::temp_directory_path() / "tinynav-test-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw std::runtime_error("Cannot create test directory");
        path = name;
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct DinoSession final : infrastructure::InferenceSession {
    std::vector<infrastructure::TensorSpec> inputs() const override {
        return {{"pixel_values", {1, 3, 224, 224}}};
    }
    infrastructure::TensorMap run(const infrastructure::TensorMap& inputs) override {
        const auto& tensor = inputs.at("pixel_values");
        infrastructure::validate_tensor(tensor);
        REQUIRE(std::abs(tensor.values[0] - (1 - 0.485) / 0.229) < 1e-6);
        REQUIRE(std::abs(tensor.values.back() - (1 - 0.406) / 0.225) < 1e-6);
        infrastructure::Tensor out{{1, 257, 768}, std::vector<float>(257 * 768)};
        out.values[0] = 3;
        out.values[1] = 4;
        for (int row = 1; row < 257; ++row) {
            out.values[768 * row + 5] = 3.0F;
            out.values[768 * row + row + 10] = 4.0F;
        }
        return {{"last_hidden_state", std::move(out)}};
    }
};

void descriptor_test() {
    DinoSession session;
    cv::Mat gray(100, 140, CV_8U, cv::Scalar(255));
    const auto data = mapping::detail::describe(gray, &session);
    REQUIRE(data.embedding.size() == cv::Size(768, 1));
    REQUIRE(data.tokens.size() == cv::Size(768, 256));
    REQUIRE(std::abs(data.embedding.at<float>(0, 0) - 0.6) < 1e-6);
    REQUIRE(std::abs(data.tokens.at<float>(0, 11) - 0.8) < 1e-6);

    cv::Mat tokens = (cv::Mat_<float>(2, 2) << 3, 4, -3, -4);
    cv::Mat centres = (cv::Mat_<float>(2, 2) << 1, 0, -1, 0);
    auto d = mapping::detail::vlad(tokens, centres);
    const cv::Mat expected = (cv::Mat_<float>(1, 4) << -1, 2, 1, -2);
    REQUIRE(cv::norm(d - expected / std::sqrt(10.0)) < 1e-6);
}

constexpr std::int64_t t0 = 1'791'054'787'359'498'704LL;

maps::Keyframe sample() {
    maps::Keyframe frame;
    auto& f = frame.features;
    f.timestamp_ns = t0;
    f.image_size = {320, 240};
    f.intrinsics = {210, 0, 160, 0, 205, 120, 0, 0, 1};
    frame.depth_meters = cv::Mat(f.image_size, CV_32F, cv::Scalar(0.75F));
    for (int y = 24; y <= 216; y += 16) {
        for (int x = 32; x <= 288; x += 16) {
            frame.depth_meters.at<float>(y, x) = 1.5F + float((x + y) % 19) / 10;
            f.keypoints.emplace_back(x, y);
            f.valid.push_back(1);
        }
    }
    f.descriptors = cv::Mat(static_cast<int>(f.valid.size()), 32, CV_32F, cv::Scalar(1));
    return frame;
}

std::vector<frontend::FeatureMatch> identity_matches(
    const frontend::FeatureSet& a, const frontend::FeatureSet& b) {
    std::vector<frontend::FeatureMatch> out;
    for (std::size_t i = 0; i < std::min(a.valid.size(), b.valid.size()); ++i)
        out.push_back({i, i, 1.0F});
    return out;
}

void localization_test(const fs::path& path, const cv::Mat& image) {
    const mapping::Config config{nullptr, identity_matches};
    auto frame = sample();
    frame.T_map_camera(1, 3) = 0.25;
    mapping::Builder builder(path, config);
    builder.add(frame, image, 0.063);
    rejects([&] { builder.add(frame, image, 0.063); });
    rejects([&] { builder.odometry(t0, cv::Matx44d::zeros(), cv::Vec3d{}); });
    cv::Mat bgr(image.size(),CV_8UC3,cv::Scalar(80,40,10));
    rejects([&]{ builder.color(t0+1,bgr); });
    builder.color(t0,bgr,{0.6F,0.8F});
    builder.color_calibration(frame.features.intrinsics,cv::Matx44d::eye());
    builder.odometry(t0 + 1, frame.T_map_camera, cv::Vec3d(1, 2, 3));
    REQUIRE(!fs::exists(path));
    builder.finish();
    rejects([&] { builder.finish(); });
    rejects([&] { mapping::Builder duplicate(path, config); });

    const auto png = path / "images" / (std::to_string(t0) + ".png");
    REQUIRE(cv::norm(cv::imread(png, cv::IMREAD_GRAYSCALE), image) == 0);
    REQUIRE(fs::is_regular_file(path / "pois.json"));
    maps::MapStore db(path / "map.sqlite3");
    auto map = maps::load_navigation_map(db);
    REQUIRE(cv::norm(cv::imread((path / "rgb" / png.filename()).string()),bgr) == 0);
    REQUIRE(db.get(maps::Scope::Frame,t0,"semantic_embedding")->shape == std::vector<int>{2});
    REQUIRE(db.get(maps::Scope::Map,0,"T_rgb_to_infra1").has_value());
    REQUIRE(map.stamps.size() == 1 && map.stamps.front() == t0);
    REQUIRE(map.vlad_centres.size() == cv::Size(64, 32));
    REQUIRE(std::abs(cv::norm(maps::read_vlad(db, map, t0)) - 1) < 1e-6);
    REQUIRE(db.stamps(maps::Scope::Odom).front() == t0 + 1);
    REQUIRE(db.verify().odometry == 1);
    REQUIRE(map.sdf_map.at<float>(50, 10, 10) == 4.0F);
    REQUIRE(std::abs(map.sdf_map.at<float>(53, 54, 10) - 0.5F) < 1e-6);

    mapping::Localizer loc(path, config);
    auto query = sample();
    query.features.timestamp_ns += 1;
    query.depth_meters.release();  // The landmarks must come from stored depth.
    for (auto& p : query.features.keypoints) {
        const double depth = frame.depth_meters.at<float>(static_cast<int>(p.y), static_cast<int>(p.x));
        p.x -= 0.1 * frame.features.intrinsics(0, 0) / depth;
    }
    const auto found = loc.locate(query, image);
    auto expected = frame.T_map_camera;
    expected(0, 3) = 0.1;
    REQUIRE(found && cv::norm(*found - expected) < 1e-4);
    std::fill(query.features.valid.begin() + 80, query.features.valid.end(), 0);
    REQUIRE(!loc.locate(query, image));
    DinoSession dino;
    rejects([&] { mapping::Localizer incompatible(path, {&dino, identity_matches}); });
}

void loop_test(const fs::path& path, const cv::Mat& image) {
    int proposals = 0;
    mapping::Config config;
    config.match = [&](const auto& a, const auto& b) {
        ++proposals;
        return identity_matches(a, b);
    };
    mapping::Builder builder(path, config);
    auto f = sample();
    for (int i = 0; i <= 5; ++i) {
        f.features.timestamp_ns = t0 + i * 2'100'000'000LL;
        f.T_map_camera(0, 3) = 0.05 * i;
        builder.add(f, image, 0.063);
    }
    REQUIRE(proposals == 1);
    builder.finish();
    maps::MapStore db(path / "map.sqlite3");
    auto map = maps::load_navigation_map(db);
    REQUIRE(map.stamps.size() == 6);
    auto last = maps::read_keyframe(db, map, map.stamps.back(), 6);
    REQUIRE(last.T_map_camera(0, 3) > 0.01 && last.T_map_camera(0, 3) < 0.08);
}

}  // namespace

int main() {
    try {
        cv::setNumThreads(1);
        graph_test();
        descriptor_test();
        Scratch tmp;
        const auto cancel = tmp.path / "cancelled";
        {
            mapping::Builder builder(cancel, {nullptr, identity_matches});
            rejects([&] { builder.finish(); });
        }
        REQUIRE(fs::is_empty(tmp.path));
        cv::Mat gray(240, 320, CV_8U);
        cv::RNG(77).fill(gray, cv::RNG::UNIFORM, 0, 256);
        localization_test(tmp.path / "single", gray);
        loop_test(tmp.path / "loop", gray);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
