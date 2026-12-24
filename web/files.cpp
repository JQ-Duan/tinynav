#include "web/internal.hpp"
#include "maps/map_store.hpp"

#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace tinynav::web {
namespace {
bool regular(const fs::path& file) { return fs::is_regular_file(fs::symlink_status(file)); }

std::string content(const fs::path& path, std::size_t limit) {
    if (!regular(path)) throw Error(404, "File not found");
    const auto n = fs::file_size(path);
    if (n > limit) throw Error(413, "File too large");
    std::string body(n, '\0');
    if (!std::ifstream(path, std::ios::binary).read(body.data(), n))
        throw Error(500, "Could not read file");
    return body;
}

struct Grid {
    cv::Vec4f meta;
    cv::Mat values;
    explicit Grid(const fs::path& dir, bool sdf) {
        if (!has_db(dir)) throw Error(404, "No C++ map available");
        maps::MapStore db(dir / "map.sqlite3");
        auto origin = db.get(maps::Scope::Map, 0, "occupancy_meta");
        auto field = db.get(maps::Scope::Map, 0, sdf ? "sdf_map" : "occupancy_grid");
        if (!origin || origin->dtype != "<f4" || origin->shape != std::vector<int>{4} ||
            !field || field->dtype != (sdf ? "<f4" : "|u1") || field->shape.size() != 3)
            throw Error(422, "Invalid map grid or metadata");
        std::memcpy(meta.val, origin->data.data(), sizeof(meta.val));
        values = field->to_mat();
        if (!cv::checkRange(meta) || meta[3] <= 0 || values.empty()) throw Error(422, "Invalid grid");
    }

    Value info() const {
        auto v = Value(Json::objectValue);
        v["origin_x"] = meta[0]; v["origin_y"] = meta[1]; v["resolution"] = meta[3];
        v["width"] = values.size[0]; v["height"] = values.size[1];
        return v;
    }

    std::string png() const {
        // Axis order is X,Y,Z in the database, top-down Y,X on the Dart canvas.
        const int nx = values.size[0], ny = values.size[1], nz = values.size[2];
        cv::Mat image(ny, nx, CV_8UC3);
        for (int x = 0; x < nx; ++x)
            for (int y = 0; y < ny; ++y) {
                auto col = values.ptr<unsigned char>(x, y);
                auto code = *std::max_element(col, col + nz);
                const unsigned char color = code == 2 ? 35 : code == 1 ? 210 : 128;
                image.at<cv::Vec3b>(ny - 1 - y, x) = cv::Vec3b::all(color);
            }
        std::vector<unsigned char> bytes;
        if (!cv::imencode(".png", image, bytes)) throw Error(500, "Could not encode map");
        return {bytes.begin(), bytes.end()};
    }

    void snap(Value& p) const {
        const double ix = std::nearbyint((p[0].asDouble() - meta[0]) / meta[3]);
        const double iy = std::nearbyint((p[1].asDouble() - meta[1]) / meta[3]);
        p[2] = 0.;
        if (ix < -8 || iy < -8 || ix >= values.size[0] + 8. || iy >= values.size[1] + 8.) return;
        float best = std::numeric_limits<float>::infinity();
        for (int x = std::max(0, int(ix) - 8); x < std::min(values.size[0], int(ix) + 9); ++x)
            for (int y = std::max(0, int(iy) - 8); y < std::min(values.size[1], int(iy) + 9); ++y) {
                const auto* dist = values.ptr<float>(x, y);
                for (int z = 0; z < values.size[2]; ++z) {
                    if (!std::isfinite(dist[z]) || dist[z] > 0.5f || dist[z] >= best) continue;
                    best = dist[z];
                    p[0] = meta[0] + x * double(meta[3]);
                    p[1] = meta[1] + y * double(meta[3]);
                    p[2] = meta[2] + z * double(meta[3]);
                }
            }
    }
};

void save_pois(const fs::path& dir, const Value& pois) {
    auto tmp = (dir / ".pois.XXXXXX").string();
    auto bytes = encode(pois);
    int fd = ::mkstemp(tmp.data());
    if (fd < 0) throw Error(500, "Cannot open POI file");
    bool written = ::write(fd, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size());
    if (::close(fd) != 0 || !written || ::rename(tmp.c_str(), (dir / "pois.json").c_str()) != 0) {
        ::unlink(tmp.c_str());
        throw Error(500, "Cannot save POI file");
    }
}
}  // namespace

Value parse(const std::string& body) {
    Json::CharReaderBuilder builder;
    builder["rejectDupKeys"] = true;
    builder["allowComments"] = false;
    builder["failIfExtra"] = true;
    builder["stackLimit"] = 64;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    std::string errors;
    Value data;
    if (!reader->parse(body.data(), body.data() + body.size(), &data, &errors) || !data.isObject())
        throw Error(400, "Expected a JSON object");
    return data;
}

std::string encode(const Value& data) {
    Json::StreamWriterBuilder builder;
    builder["indentation"] = "";
    builder["emitUTF8"] = true;
    return Json::writeString(builder, data);
}

double number(const Value& v) {
    if (!v.isNumeric() || !std::isfinite(v.asDouble())) throw Error(422, "Expected a finite number");
    return v.asDouble();
}

Value ok() { Value out; out["ok"] = true; return out; }
Value point(double x, double y) { Value p; p["x"] = x; p["y"] = y; return p; }

double modified(const fs::path& file) {
    struct stat st{};
    if (::lstat(file.c_str(), &st)) return 0;
    return st.st_mtim.tv_sec + st.st_mtim.tv_nsec * 1e-9;
}

fs::path child(const fs::path& dir, const std::string& name) {
    if (name.empty() || name.size() > 255 || name[0] == '.' ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
            != std::string::npos || fs::is_symlink(dir) || fs::is_symlink(dir / name))
        throw Error(400, "Invalid file name or symbolic link");
    return dir / name;
}

bool has_db(const fs::path& dir) {
    return !dir.empty() && !fs::is_symlink(dir) && regular(dir / "map.sqlite3");
}


Value files(const fs::path& dir, const fs::path& excluded, bool bags, bool require_depth) {
    std::vector<Value> entries;
    if (fs::is_symlink(dir)) throw Error(400, "Unexpected symlink");
    for (const auto& f : fs::directory_iterator(dir)) {
        const auto name = f.path().filename().string();
        if (f.path() == excluded || f.is_symlink() || name.front() == '.' || !f.is_directory()) continue;
        Value e;
        if (bags) {
            auto check = inspect_bag(f.path(), require_depth);
            if (!check.nonempty) continue;
            e["ready"] = check.ready();
            e["error"] = check.error;
        }
        std::uintmax_t size = 0;
        for (const auto& part : fs::recursive_directory_iterator(f.path()))
            if (!part.is_symlink() && part.is_regular_file()) size += part.file_size();
        e["name"] = name; e["size"] = Json::UInt64(size);
        e["mtime"] = modified(f.path()); e["is_dir"] = true;
        entries.push_back(e);
    }
    std::sort(entries.begin(), entries.end(), [](const Value& a, const Value& b) {
        return a["mtime"].asDouble() > b["mtime"].asDouble();
    });
    Value out;
    out["files"] = Value(Json::arrayValue);
    for (auto& e : entries) out["files"].append(std::move(e));
    return out;
}

Value read_pois(const fs::path& dir) {
    if (!has_db(dir)) throw Error(404, "No map selected");
    auto file = dir / "pois.json";
    if (fs::is_symlink(file)) throw Error(400, "Invalid POI file");
    return fs::exists(file) ? parse(content(file, 4 << 20)) : Value(Json::objectValue);
}

Response map_request(const fs::path& dir, bool named, bool image) {
    Grid grid(dir, false);
    if (image) return {grid.png(), "image/png"};
    Value out = grid.info();
    if (named) {
        out["imageUrl"] = "/map/preview/" + dir.filename().string() + "/image";
        out["pois"] = Value(Json::arrayValue);
        for (const auto& poi : read_pois(dir)) out["pois"].append(poi);
    } else out["imageUrl"] = "/map/image";
    return {encode(out)};
}

Value edit_poi(const fs::path& dir, bool snap, const Value& body, const std::string& remove_id) {
    auto pois = read_pois(dir);
    if (!remove_id.empty()) {
        Value removed;
        if (!pois.removeMember(remove_id, &removed)) throw Error(404, "Unknown POI");
        save_pois(dir, pois);
        return ok();
    }
    if (!body["position"].isArray() || body["position"].size() != 3 ||
        !body["name"].isString() || body["name"].asString().size() > 256)
        throw Error(422, "Expected a name and [x,y,z]");
    Value poi;
    poi["name"] = body["name"];
    for (const auto& v : body["position"]) poi["position"].append(number(v));
    if (snap) Grid(dir, true).snap(poi["position"]);
    int id = 0;
    for (const auto& key : pois.getMemberNames()) {
        int old = std::stoi(key);
        if (old == std::numeric_limits<int>::max()) throw Error(409, "No more POI ids");
        id = std::max(id, old + 1);
    }
    poi["id"] = id;
    pois[std::to_string(id)] = poi;
    save_pois(dir, pois);
    return poi;
}

Response asset(const fs::path& site, const std::vector<std::string>& components) {
    if (site.empty()) throw Error(404, "Unknown route");
    fs::path file = site;
    for (const auto& part : components) {
        file /= part;
        if (fs::is_symlink(file)) throw Error(404, "Unknown asset");
    }
    if (components.empty()) file /= "index.html";
    static const std::map<std::string, std::string> types{
        {".html","text/html; charset=utf-8"}, {".js","application/javascript"}, {".mjs","application/javascript"},
        {".js.map","application/json"}, {".json","application/json"}, {".wasm","application/wasm"},
        {".png","image/png"}, {".ico","image/x-icon"}, {".svg","image/svg+xml"}, {".jpg","image/jpeg"},
        {".ttf","font/ttf"}, {".woff2","font/woff2"}, {".otf","font/otf"}, {".css","text/css"}};
    auto it = types.find(file.extension().string());
    return {content(file, 64 << 20), it == types.end() ? "application/octet-stream" : it->second};
}

Value sysinfo(const fs::path& root) {
    Value out;
    auto cpu = [] {
        std::ifstream f("/proc/stat");
        std::string label; f >> label;
        std::uint64_t total{}, idle{}, tick{};
        for (int i = 0; i < 8; ++i) {
            f >> tick; total += tick;
            if (i == 3 || i == 4) idle += tick;
        }
        return std::pair{total, idle};
    };
    // Route calls are serialized. Subsequent polls report load since last sample.
    static auto prior = std::pair<std::uint64_t, std::uint64_t>{};
    auto now = cpu();
    auto delta = now.first - prior.first;
    out["cpu_percent"] = delta ? 100. * (1 - double(now.second - prior.second) / delta) : 0.;
    prior = now;
    std::string line;
    double total = 0, available = 0;
    std::ifstream mem("/proc/meminfo");
    while (std::getline(mem, line)) {
        std::istringstream row(line);
        std::string key; row >> key;
        if (key == "MemTotal:") row >> total;
        if (key == "MemAvailable:") row >> available;
    }
    out["mem_percent"] = total ? 100. * (1 - available / total) : 0.;
    out["mem_total_gb"] = total / (1 << 20);
    out["mem_used_gb"] = (total - available) / (1 << 20);
    auto disk = fs::space(root);
    out["disk_percent"] = disk.capacity ? 100. * (1 - double(disk.free) / disk.capacity) : 0.;
    out["disk_total_gb"] = double(disk.capacity) / (1 << 30);
    out["disk_used_gb"] = double(disk.capacity - disk.free) / (1 << 30);
    double gpu;
    out["gpu_percent"] = Value();
    if (std::ifstream("/sys/devices/gpu.0/load") >> gpu) out["gpu_percent"] = gpu / 10.;
    return out;
}
}  // namespace tinynav::web
