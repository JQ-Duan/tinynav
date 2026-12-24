#include "maps/navigation_map.hpp"

#include <sqlite3.h>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
using namespace tinynav::maps;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

template <typename F> void rejects(F action) {
    try { action(); } catch (const std::exception&) { return; }
    throw std::runtime_error("Expected rejection");
}

struct TempDirectory {
    std::filesystem::path path;
    TempDirectory() {
        char pattern[] = "/tmp/tinynav-map-test-XXXXXX";
        if (!::mkdtemp(pattern)) throw std::runtime_error("Cannot create temporary directory");
        path = pattern;
    }
    ~TempDirectory() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void modify(const std::filesystem::path& file, const char* sql) {
    sqlite3* db = nullptr;
    CHECK(sqlite3_open(file.c_str(), &db) == SQLITE_OK);
    CHECK(sqlite3_exec(db, sql, nullptr, nullptr, nullptr) == SQLITE_OK);
    CHECK(sqlite3_close(db) == SQLITE_OK);
}

void conversions() {
    const cv::Mat values = (cv::Mat_<double>(2, 3) << 11, 2, 3, 44, 5, 6);
    auto input = values.colRange(1, 3);
    CHECK(!input.isContinuous());
    auto saved = Array::from_mat(input);
    CHECK(saved.dtype == "<f8" && saved.shape == std::vector<int>({2, 2}));
    auto restored = saved.to_mat();
    CHECK(restored.type() == CV_64F && cv::norm(restored, input) == 0);
    restored.setTo(0);
    CHECK(cv::norm(saved.to_mat(), input) == 0);
    int dims[] = {2, 3, 4};
    cv::Mat grid(3, dims, CV_8U, cv::Scalar(42));
    auto bytes = Array::from_mat(grid);
    CHECK(bytes.shape == std::vector<int>({2, 3, 4}));
    CHECK(cv::norm(bytes.to_mat(), grid) == 0);
    const Array scalar{"|u1", {}, {123}};
    CHECK(scalar.to_mat().at<unsigned char>(0, 0) == 123);
    const Array wide{"<i8", {1}, std::vector<std::uint8_t>(8, 255)};
    wide.validate();
    rejects([&] { wide.to_mat(); });
    rejects([] { Array{">f4", {1}, {1, 2, 3, 4}}.validate(); });
    rejects([] { Array{"<f4", {-1}, {}}.validate(); });
    rejects([] { Array{"<f8", {INT_MAX, INT_MAX}, {}}.validate(); });
    rejects([] { Array{"<u4", {2}, {1, 2, 3, 4}}.validate(); });
    rejects([] { Array::from_mat(cv::Mat(3, 3, CV_8UC3)); });
}

void navigation() {
    TempDirectory temp;
    MapStore db(temp.path / "map.sqlite3", OpenMode::Create);
    const cv::Matx33d K(200, 0, 1, 0, 200, 1, 0, 0, 1);
    auto baseline = Array::from_mat(cv::Mat(1, 1, CV_64F, cv::Scalar(0.063)));
    baseline.shape.clear();
    auto meta = Array::from_mat(cv::Mat(cv::Vec4f(1, 2, 3, 0.1f)));
    meta.shape = {4};
    int dims[] = {2, 3, 4};
    db.write(Scope::Map, 0, {
        {"intrinsics", Array::from_mat(cv::Mat(K))},
        {"baseline", baseline},
        {"occupancy_meta", meta},
        {"occupancy_grid", Array::from_mat(cv::Mat(3, dims, CV_8U, cv::Scalar(2)))},
        {"sdf_map", Array::from_mat(cv::Mat(3, dims, CV_32F, cv::Scalar(0.5)))},
        {"vlad_centres", Array::from_mat(cv::Mat(2, 3, CV_32F, cv::Scalar(1)))}
    });
    rejects([&] { load_navigation_map(db); });
    Keyframe frame;
    frame.depth_meters = cv::Mat(2, 2, CV_32F, cv::Scalar(1));
    frame.features.image_size = {2, 2};
    frame.features.intrinsics = K;
    frame.features.descriptors = cv::Mat(1, 4, CV_32F, cv::Scalar(0.5));
    frame.features.keypoints = {{0, 0}};
    frame.features.valid = {1};
    frame.features.timestamp_ns = 88;
    db.write(Scope::Frame, 88, encode_keyframe(frame));
    rejects([&] { load_navigation_map(db); });  // No retrieval index yet.
    auto vlad = Array::from_mat(cv::Mat(6, 1, CV_32F, cv::Scalar(0.25)));
    vlad.shape = {6};
    db.write(Scope::Frame, 88, {{"vlad_descriptor", vlad}});
    auto map = load_navigation_map(db);
    CHECK(map.origin == cv::Vec3f(1, 2, 3) && map.resolution_m == 0.1f);
    CHECK(map.stamps.size() == 1 && map.stamps.front() == 88);
    CHECK(map.occupancy_grid.size[2] == 4 && map.sdf_map.total() == 24);
    CHECK(read_keyframe(db, map, 88, 3).features.frame_id == 3);
    CHECK(read_vlad(db, map, 88).size() == cv::Size(6, 1));
    vlad.shape = {3};
    vlad.data.resize(12);
    db.write(Scope::Frame, 88, {{"vlad_descriptor", vlad}}, WriteMode::Upsert);
    rejects([&] { read_vlad(db, map, 88); });
    db.write(Scope::Map, 0, {{"sdf_map", vlad}}, WriteMode::Upsert);
    rejects([&] { load_navigation_map(db); });
}

void database() {
    TempDirectory temp;
    const auto path = temp.path / "map.sqlite3";
    const std::int64_t stamp = 1791054787359498704LL;
    // Adjacent nanoseconds collapse to one value in a double.
    CHECK(static_cast<double>(stamp) == static_cast<double>(stamp + 1));
    const Array depth{"<f4", {1, 2}, {1, 0, 192, 127, 0, 0, 0, 128}};
    const Array empty{"|u1", {0}, {}};
    const Array mask{"|b1", {2}, {0, 1}};
    rejects([&] { MapStore missing(path); });
    rejects([&] { MapStore missing(path, OpenMode::Update); });
    CHECK(!std::filesystem::exists(path));
    {
        MapStore db(path, OpenMode::Create);
        rejects([&] { MapStore duplicate(path, OpenMode::Create); });
        db.write(Scope::Map, 0, {{"empty", empty}});
        db.write(Scope::Frame, stamp + 1, {{"depth", depth}});
        db.write(Scope::Frame, stamp, {{"depth", depth}, {"mask", mask}});
        db.write(Scope::Odom, stamp, {{"mask", mask}});
        rejects([&] { db.write(Scope::Map, 5, {{"wrong", mask}}); });
        rejects([&] { db.write(Scope::Frame, stamp, {{"a", mask}, {"depth", depth}}); });
        CHECK(!db.get(Scope::Frame, stamp, "a"));
        rejects([&] { db.write(Scope::Frame, stamp, {{"a", mask}, {"bad", {}}}); });
        CHECK(!db.get(Scope::Frame, stamp, "a"));
        rejects([&] { db.read(Scope::Frame, stamp, {"unknown"}); });
        CHECK(db.read(Scope::Frame, stamp, {"mask"}).size() == 1);
        CHECK(db.read(Scope::Frame, stamp).size() == 2);
        CHECK(db.stamps(Scope::Frame) == std::vector<std::int64_t>({stamp, stamp + 1}));
        CHECK(db.stamps(Scope::Frame, "mask") == std::vector<std::int64_t>({stamp}));
        CHECK(db.get(Scope::Map, 0, "empty")->data.empty());
        CHECK(db.get(Scope::Frame, stamp, "depth")->data == depth.data);
        const auto stats = db.verify();
        CHECK(stats.frames == 2 && stats.arrays == 5 && stats.odometry == 1 && stats.bytes == 20);
    }
    {
        MapStore db(path, OpenMode::Update);
        db.write(Scope::Frame, stamp, {{"mask", empty}}, WriteMode::Upsert);
    }
    {
        MapStore db(path);
        rejects([&] { db.write(Scope::Frame, 0, {{"depth", depth}}); });
        CHECK(db.get(Scope::Frame, stamp, "mask")->data.empty());
        CHECK(db.get(Scope::Odom, stamp, "mask")->data == mask.data);
        CHECK(db.get(Scope::Frame, stamp, "depth")->data == depth.data);
    }
    modify(path, "UPDATE arrays SET shape='1,2,' WHERE name='depth'");
    rejects([&] { MapStore(path).verify(); });
    modify(path, "UPDATE arrays SET shape='999' WHERE name='depth'");
    rejects([&] { MapStore(path).get(Scope::Frame,stamp,"depth"); });
    modify(path, "PRAGMA user_version=2");
    rejects([&] { MapStore unsupported(path); });
    modify(path, "PRAGMA user_version=1; PRAGMA application_id=0");
    rejects([&] { MapStore foreign(path, OpenMode::Update); });
}
}  // namespace

int main() {
    try {
        conversions();
        database();
        navigation();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
