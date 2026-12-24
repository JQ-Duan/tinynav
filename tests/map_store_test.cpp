#include "maps/map_store.hpp"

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
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
