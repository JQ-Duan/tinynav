#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tinynav::maps {

// NumPy dtype.str, little endian, C order. Shape {} is a scalar, {0} is empty.
// Array owns its bytes. Mat conversions copy, preserving strided input values.
struct Array {
    std::string dtype;
    std::vector<int> shape;
    std::vector<std::uint8_t> data;

    static Array from_mat(const cv::Mat& mat);
    cv::Mat to_mat() const;
    void validate() const;
};

using Fields = std::map<std::string, Array>;

enum class Scope { Map, Frame, Odom };
enum class OpenMode { ReadOnly, Create, Update };
enum class WriteMode { Insert, Upsert };

struct StoreStats {
    std::int64_t arrays{};
    std::int64_t bytes{};
    std::int64_t frames{};
    std::int64_t odometry{};
};

// One connection per owner. Create never overwrites, Update requires a v1 map.
// Each write is one transaction. Upsert changes only the fields supplied.
class MapStore {
public:
    explicit MapStore(const std::filesystem::path& file, OpenMode mode = OpenMode::ReadOnly);
    ~MapStore();
    MapStore(const MapStore&) = delete;
    MapStore& operator=(const MapStore&) = delete;

    void write(Scope scope, std::int64_t stamp_ns, const Fields& fields,
               WriteMode mode = WriteMode::Insert);
    std::optional<Array> get(Scope scope, std::int64_t stamp_ns, const std::string& name) const;
    // Empty names selects all fields. A requested missing field is an error.
    Fields read(Scope scope, std::int64_t stamp_ns,
                const std::vector<std::string>& names = {}) const;
    // Ordered unique timestamps. Filter by field without loading its data.
    std::vector<std::int64_t> stamps(Scope scope, const std::string& name = {}) const;
    StoreStats verify() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tinynav::maps
