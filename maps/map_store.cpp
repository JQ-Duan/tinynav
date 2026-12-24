#include "maps/map_store.hpp"
#include "map_schema.hpp"

#include <sqlite3.h>

#include <charconv>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace tinynav::maps {
namespace {

void check(int status, sqlite3* db) {
    if (status != SQLITE_OK) throw std::runtime_error(sqlite3_errmsg(db));
}

void execute(sqlite3* db, const char* sql) {
    check(sqlite3_exec(db, sql, nullptr, nullptr, nullptr), db);
}

const char* scope_name(Scope scope) {
    switch (scope) {
    case Scope::Map: return "map";
    case Scope::Frame: return "frame";
    case Scope::Odom: return "odom";
    }
    throw std::invalid_argument("Unknown map scope");
}

void check_name(const std::string& name) {
    if (name.empty() || name.size() > 255 || name.find('\0') != std::string::npos)
        throw std::invalid_argument("Invalid map field name");
}

struct Format {
    const char* name;
    int cv_depth;
    std::size_t bytes;
};

constexpr Format formats[] = {
    {"|u1", CV_8U, 1}, {"|i1", CV_8S, 1}, {"<u2", CV_16U, 2}, {"<i2", CV_16S, 2},
    {"<i4", CV_32S, 4}, {"<f2", CV_16F, 2}, {"<f4", CV_32F, 4}, {"<f8", CV_64F, 8},
    {"|b1", CV_8U, 1}, {"<u4", -1, 4}, {"<i8", -1, 8}, {"<u8", -1, 8}
};

const Format& format_of(const std::string& dtype) {
    for (const auto& f : formats) if (dtype == f.name) return f;
    throw std::invalid_argument("Unsupported map dtype: " + dtype);
}

void require_little_endian() {
    const std::uint16_t word = 1;
    if (*reinterpret_cast<const unsigned char*>(&word) != 1)
        throw std::runtime_error("OpenCV map conversion requires a little-endian host");
}

void check_size(const std::string& dtype, const std::vector<int>& shape, std::size_t bytes) {
    if (shape.size() > 32) throw std::invalid_argument("Too many dimensions");
    std::size_t n = format_of(dtype).bytes;
    for (int dim : shape) {
        if (dim < 0 || (dim && n > static_cast<std::size_t>(INT_MAX / dim)))
            throw std::invalid_argument("Invalid or oversized map dimension");
        n *= dim;
    }
    if (n != bytes) throw std::invalid_argument("Map dtype, shape and byte count disagree");
}

std::string shape_text(const std::vector<int>& shape) {
    std::string out;
    for (int dim : shape) {
        if (!out.empty()) out += ',';
        out += std::to_string(dim);
    }
    return out;
}

std::vector<int> parse_shape(const std::string& text) {
    std::vector<int> out;
    auto p = text.data();
    const auto end = p + text.size();
    while (p < end) {
        int dim;
        auto result = std::from_chars(p, end, dim);
        if (result.ec != std::errc{} || dim < 0 || out.size() == 32)
            throw std::runtime_error("Malformed map shape");
        out.push_back(dim);
        p = result.ptr;
        if (p == end) break;
        if (*p++ != ',' || p == end) throw std::runtime_error("Malformed map shape");
    }
    return out;
}

class Statement {
public:
    Statement(sqlite3* db, const char* sql) : db_(db) {
        check(sqlite3_prepare_v2(db, sql, -1, &stmt_, nullptr), db);
    }
    ~Statement() { sqlite3_finalize(stmt_); }
    Statement(const Statement&) = delete;
    Statement& operator=(const Statement&) = delete;

    void bind(int i, const std::string& value) {
        check(sqlite3_bind_text(stmt_, i, value.data(), static_cast<int>(value.size()),
                                SQLITE_TRANSIENT), db_);
    }
    void key(Scope scope, std::int64_t stamp) {
        if (scope == Scope::Map && stamp != 0)
            throw std::invalid_argument("Map fields require stamp zero");
        bind(1, scope_name(scope));
        check(sqlite3_bind_int64(stmt_, 2, stamp), db_);
    }
    void insert(const std::string& name, const Array& a) {
        check_name(name);
        a.validate();
        bind(3, name);
        bind(4, a.dtype);
        bind(5, shape_text(a.shape));
        // Bind a non-null pointer even for a zero-length BLOB.
        const void* data = a.data.empty() ? static_cast<const void*>("") : a.data.data();
        check(sqlite3_bind_blob64(stmt_, 6, data, a.data.size(), SQLITE_STATIC), db_);
        next();
        check(sqlite3_reset(stmt_), db_);
    }
    bool next() {
        int status = sqlite3_step(stmt_);
        if (status == SQLITE_ROW) return true;
        if (status != SQLITE_DONE) throw std::runtime_error(sqlite3_errmsg(db_));
        return false;
    }
    std::int64_t number(int col) const {
        if (sqlite3_column_type(stmt_, col) != SQLITE_INTEGER)
            throw std::runtime_error("Expected an integer in map database");
        return sqlite3_column_int64(stmt_, col);
    }
    std::string text(int col) const {
        if (sqlite3_column_type(stmt_, col) != SQLITE_TEXT)
            throw std::runtime_error("Expected text in map database");
        const auto* p = reinterpret_cast<const char*>(sqlite3_column_text(stmt_, col));
        if (!p) throw std::runtime_error("Failed to load map text");
        return {p, static_cast<std::size_t>(sqlite3_column_bytes(stmt_, col))};
    }
    // Last three columns of a query are dtype, shape and raw data.
    Array array(int start) const {
        Array out{text(start), parse_shape(text(start + 1)), {}};
        const int col = start + 2;
        if (sqlite3_column_type(stmt_, col) != SQLITE_BLOB)
            throw std::runtime_error("Expected a map BLOB");
        const auto* bytes = static_cast<const std::uint8_t*>(sqlite3_column_blob(stmt_, col));
        const int size = sqlite3_column_bytes(stmt_, col);
        check_size(out.dtype, out.shape, size);
        if (size) {
            if (!bytes) throw std::runtime_error("Failed to load map BLOB");
            out.data.assign(bytes, bytes + size);
        }
        return out;
    }

private:
    sqlite3* db_;
    sqlite3_stmt* stmt_{};
};

std::int64_t scalar(sqlite3* db, const char* sql) {
    Statement stmt(db, sql);
    if (!stmt.next()) throw std::runtime_error("Missing SQLite result");
    return stmt.number(0);
}

}  // namespace

void Array::validate() const {
    check_size(dtype, shape, data.size());
}

Array Array::from_mat(const cv::Mat& mat) {
    require_little_endian();
    if (mat.empty() || mat.channels() != 1)
        throw std::invalid_argument("Expected a nonempty, single-channel matrix");
    Array out;
    for (const auto& f : formats) {
        if (mat.depth() == f.cv_depth) {
            out.dtype = f.name;
            break;
        }
    }
    for (int i = 0; i < mat.dims; ++i) out.shape.push_back(mat.size[i]);
    const auto size = mat.total() * mat.elemSize();
    check_size(out.dtype, out.shape, size);
    const cv::Mat packed = mat.isContinuous() ? mat : mat.clone();
    out.data.assign(packed.data, packed.data + size);
    return out;
}

cv::Mat Array::to_mat() const {
    require_little_endian();
    validate();
    const int depth = format_of(dtype).cv_depth;
    if (depth < 0) throw std::invalid_argument("No exact OpenCV type for " + dtype);
    auto dims = shape;
    while (dims.size() < 2) dims.push_back(1);
    cv::Mat result(static_cast<int>(dims.size()), dims.data(), depth);
    if (!data.empty()) std::memcpy(result.data, data.data(), data.size());
    return result;
}

struct MapStore::Impl {
    sqlite3* db{};
    ~Impl() { if (db) sqlite3_close_v2(db); }
};

MapStore::MapStore(const std::filesystem::path& file, OpenMode mode)
    : impl_(std::make_unique<Impl>()) {
    const bool create = mode == OpenMode::Create;
    if (file.empty() || file == ":memory:" || file.string().find('\0') != std::string::npos)
        throw std::invalid_argument("Expected a map database path");
    if (create) {
        // SQLite OPEN_CREATE alone would also accept an existing file.
        int fd = ::open(file.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), file.string());
        ::close(fd);
    }
    auto& db = impl_->db;
    const int flags = mode == OpenMode::ReadOnly ? SQLITE_OPEN_READONLY : SQLITE_OPEN_READWRITE;
    if (sqlite3_open_v2(file.c_str(), &db, flags, nullptr) != SQLITE_OK)
        throw std::runtime_error("Cannot open map " + file.string() + ": " + sqlite3_errmsg(db));
    check(sqlite3_busy_timeout(db, 3000), db);
    execute(db, "PRAGMA trusted_schema=OFF");
    if (create) {
        execute(db, "BEGIN EXCLUSIVE");
        execute(db, schema);
        execute(db, "COMMIT");
    }
    if (scalar(db, "PRAGMA application_id") != 0x544e4156 ||
        scalar(db, "PRAGMA user_version") != 1)
        throw std::runtime_error("Not a TinyNav v1 map database");
    Statement probe(db, "SELECT scope, stamp_ns, name, dtype, shape, data FROM arrays LIMIT 0");
}

MapStore::~MapStore() = default;

void MapStore::write(Scope scope, std::int64_t stamp, const Fields& fields, WriteMode mode) {
    if (fields.empty()) throw std::invalid_argument("Missing map fields");
    auto* db = impl_->db;
    execute(db, "BEGIN IMMEDIATE");
    try {
        Statement stmt(db, mode == WriteMode::Insert
            ? "INSERT INTO arrays(scope,stamp_ns,name,dtype,shape,data) VALUES(?,?,?,?,?,?)"
            : "INSERT INTO arrays(scope,stamp_ns,name,dtype,shape,data) VALUES(?,?,?,?,?,?) "
              "ON CONFLICT(scope,stamp_ns,name) DO UPDATE SET dtype=excluded.dtype, "
              "shape=excluded.shape, data=excluded.data");
        stmt.key(scope, stamp);
        for (const auto& [name, array] : fields) stmt.insert(name, array);
        execute(db, "COMMIT");
    } catch (...) {
        sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, nullptr);
        throw;
    }
}

std::optional<Array> MapStore::get(Scope scope, std::int64_t stamp, const std::string& name) const {
    check_name(name);
    Statement stmt(impl_->db, "SELECT dtype,shape,data FROM arrays "
                              "WHERE scope=? AND stamp_ns=? AND name=?");
    stmt.key(scope, stamp);
    stmt.bind(3, name);
    if (!stmt.next()) return {};
    return stmt.array(0);
}

Fields MapStore::read(Scope scope, std::int64_t stamp, const std::vector<std::string>& names) const {
    Fields result;
    std::string sql = "SELECT name,dtype,shape,data FROM arrays WHERE scope=? AND stamp_ns=?";
    if (!names.empty()) {
        sql += " AND name IN (?";
        for (std::size_t i = 1; i < names.size(); ++i) sql += ",?";
        sql += ")";
    }
    Statement stmt(impl_->db, sql.c_str());
    stmt.key(scope, stamp);
    int index = 3;
    for (const auto& name : names) {
        check_name(name);
        stmt.bind(index++, name);
    }
    while (stmt.next()) result.emplace(stmt.text(0), stmt.array(1));
    for (const auto& name : names)
        if (!result.count(name)) throw std::out_of_range("Missing map field: " + name);
    return result;
}

std::vector<std::int64_t> MapStore::stamps(Scope scope, const std::string& name) const {
    Statement stmt(impl_->db, name.empty()
        ? "SELECT DISTINCT stamp_ns FROM arrays WHERE scope=? ORDER BY stamp_ns"
        : "SELECT stamp_ns FROM arrays WHERE scope=? AND name=? ORDER BY stamp_ns");
    stmt.bind(1, scope_name(scope));
    if (!name.empty()) {
        check_name(name);
        stmt.bind(2, name);
    }
    std::vector<std::int64_t> times;
    while (stmt.next()) times.push_back(stmt.number(0));
    return times;
}

StoreStats MapStore::verify() const {
    auto* db = impl_->db;
    Statement integrity(db, "PRAGMA quick_check");
    if (!integrity.next() || integrity.text(0) != "ok")
        throw std::runtime_error("SQLite integrity check failed");
    StoreStats stats;
    Statement stmt(db, "SELECT scope,stamp_ns,name,dtype,shape,data FROM arrays");
    while (stmt.next()) {
        const auto scope = stmt.text(0);
        const auto stamp = stmt.number(1);
        const auto name = stmt.text(2);
        if ((scope != "map" && scope != "frame" && scope != "odom") ||
            (scope == "map" && stamp != 0)) throw std::runtime_error("Invalid map key");
        check_name(name);
        try {
            stats.bytes += static_cast<std::int64_t>(stmt.array(3).data.size());
        } catch (const std::exception& error) {
            throw std::runtime_error(scope + "/" + std::to_string(stamp) + "/" + name +
                                     ": " + error.what());
        }
        ++stats.arrays;
    }
    stats.frames = scalar(db, "SELECT count(DISTINCT stamp_ns) FROM arrays WHERE scope='frame'");
    stats.odometry = scalar(db, "SELECT count(DISTINCT stamp_ns) FROM arrays WHERE scope='odom'");
    return stats;
}

}  // namespace tinynav::maps
