#include "web/internal.hpp"

#include <rclcpp/rclcpp.hpp>
#include <rosbag2_cpp/writer.hpp>
#include <rosbag2_storage/metadata_io.hpp>
#include <sqlite3.h>
#include <fstream>
#include <set>

namespace tinynav::web {
namespace {
using Database = std::unique_ptr<sqlite3, decltype(&sqlite3_close)>;
using Query = std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)>;

Database open_db(const fs::path& path) {
    sqlite3* raw{};
    int status = sqlite3_open_v2(path.c_str(), &raw, SQLITE_OPEN_READONLY, nullptr);
    Database db(raw, sqlite3_close);
    if (status != SQLITE_OK) throw Error(422, "Unreadable rosbag");
    return db;
}

Query query(const Database& db, const char* sql) {
    sqlite3_stmt* stmt{};
    if (sqlite3_prepare_v2(db.get(), sql, -1, &stmt, nullptr) != SQLITE_OK)
        throw Error(422, "Invalid rosbag storage");
    return Query(stmt, sqlite3_finalize);
}

Value imu_report(const fs::path& path) {
    auto db = open_db(path);
    auto rows = query(db, "SELECT substr(m.data,1,12) FROM messages m JOIN topics t "
                          "ON m.topic_id=t.id WHERE t.name='/camera/camera/imu' "
                          "ORDER BY m.timestamp,m.id");
    std::int64_t first = 0, previous = 0, longest = 0;
    int count = 0, order = 0, gaps = 0, code;
    while ((code = sqlite3_step(rows.get())) == SQLITE_ROW) {
        auto p = static_cast<const unsigned char*>(sqlite3_column_blob(rows.get(), 0));
        if (sqlite3_column_bytes(rows.get(), 0) != 12 || p[0] != 0 || p[1] > 1)
            throw Error(422, "Invalid IMU header");
        auto word = [p](int offset) {
            std::uint32_t value = 0;
            for (int i = 0; i < 4; ++i)
                value = (value << 8) | p[offset + (p[1] ? 3 - i : i)];
            return value;
        };
        if (word(8) >= 1000000000) throw Error(422, "Invalid IMU timestamp");
        const std::int64_t ns = static_cast<std::int32_t>(word(4)) * 1000000000LL + word(8);
        if (!count++) first = ns;
        else {
            const auto delta = ns - previous;
            order += delta <= 0;
            gaps += delta > 50000000;
            longest = std::max(longest, delta);
        }
        previous = ns;
    }
    if (code != SQLITE_DONE) throw Error(422, "Cannot inspect IMU data");
    Value info;
    info["samples"] = count; info["nonmonotonic"] = order; info["gaps_over_50ms"] = gaps;
    info["max_gap_s"] = longest * 1e-9; info["limit_s"] = 0.05;
    info["duration_s"] = (previous - first) * 1e-9;
    info["ok"] = count >= 200 && order == 0 && gaps == 0;
    return info;
}

const std::set<std::string> topics_to_record{
    "/camera/camera/infra1/camera_info", "/camera/camera/infra1/image_rect_raw",
    "/camera/camera/infra1/metadata", "/camera/camera/infra2/camera_info",
    "/camera/camera/infra2/image_rect_raw", "/camera/camera/infra2/metadata",
    "/camera/camera/depth/image_rect_raw", "/camera/camera/extrinsics/depth_to_infra1",
    "/camera/camera/extrinsics/depth_to_infra2", "/camera/camera/imu",
    "/slam/odometry_visual", "/slam/odometry", "/slam/imu_bias", "/zed/capture_diagnostics",
    "/camera/camera/color/image_raw", "/camera/camera/color/camera_info",
    "/camera/camera/color/image_rect_raw/compressed", "/camera/camera/vio_image", "/tf_static"
};
}  // namespace

BagStatus inspect_bag(const fs::path& dir, bool require_depth) {
    if (dir.empty()) return {};
    try {
        if (fs::is_symlink(dir) || !fs::is_directory(dir))
            return {false, "Missing bag directory"};
        auto file = dir / "metadata.yaml";
        if (!fs::is_regular_file(fs::symlink_status(file)) || fs::file_size(file) > (8 << 20))
            return {false, "Missing or invalid bag metadata.yaml"};
        const auto meta = rosbag2_storage::MetadataIo().read_metadata(dir.string());
        if (meta.storage_identifier != "sqlite3" || meta.relative_file_paths.empty())
            return {false, "Expected a rosbag2 SQLite directory"};
        if (meta.message_count == 0) return {false, "No recorded messages"};

        // Match runtime/replay.cpp. Camera depth is optional for Retinify.
        const std::string camera = "/camera/camera/";
        std::map<std::string, std::string> required{
            {camera + "imu", "sensor_msgs/msg/Imu"},
            {camera + "infra1/image_rect_raw", "sensor_msgs/msg/Image"},
            {camera + "infra2/image_rect_raw", "sensor_msgs/msg/Image"},
            {camera + "infra1/camera_info", "sensor_msgs/msg/CameraInfo"},
            {camera + "infra2/camera_info", "sensor_msgs/msg/CameraInfo"}};
        if (require_depth) required[camera + "depth/image_rect_raw"] = "sensor_msgs/msg/Image";

        auto declared = required;
        for (const auto& topic : meta.topics_with_message_count) {
            const auto& t = topic.topic_metadata;
            auto it = declared.find(t.name);
            if (it != declared.end() && topic.message_count && t.type == it->second &&
                t.serialization_format == "cdr") declared.erase(it);
        }
        bool found = false;
        for (const auto& part : meta.relative_file_paths) {
            const fs::path path = child(dir, part);
            if (path.extension() != ".db3" || !fs::is_regular_file(path))
                return {false, "Missing SQLite recording file"};
            auto db = open_db(path);
            // Stop at the first sample of each required topic. Never load image blobs.
            auto rows = query(db, "SELECT t.name,t.type,t.serialization_format FROM messages m "
                                  "JOIN topics t ON m.topic_id=t.id WHERE length(m.data)>4");
            while (!required.empty()) {
                int code = sqlite3_step(rows.get());
                if (code == SQLITE_DONE) break;
                if (code != SQLITE_ROW) throw Error(422, "Cannot inspect rosbag messages");
                found = true;
                if (!declared.empty()) break;
                auto field = [&](int i) -> std::string {
                    const auto* str = sqlite3_column_text(rows.get(), i);
                    return str ? reinterpret_cast<const char*>(str) : "";
                };
                auto it = required.find(field(0));
                if (it != required.end() && field(1) == it->second && field(2) == "cdr")
                    required.erase(it);
            }
        }
        if (!found) return {false, "No readable messages recorded"};
        const auto& missing = declared.empty() ? required : declared;
        if (!missing.empty()) {
            std::string detail = "Missing or invalid mapping topics";
            for (const auto& topic : missing) detail += " " + topic.first;
            return {true, detail};
        }
        return {true, {}};
    } catch (const Error& e) {
        return {false, e.what()};
    } catch (const std::exception&) {
        return {false, "Invalid or unreadable bag metadata"};
    }
}

class Recorder {
    fs::path path_;
    rclcpp::Node::SharedPtr node_;
    rclcpp::executors::SingleThreadedExecutor executor_;
    std::unique_ptr<rosbag2_cpp::Writer> writer_;
    std::map<std::string, std::shared_ptr<rclcpp::GenericSubscription>> subscriptions_;
    rclcpp::TimerBase::SharedPtr discovery_;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::string error_;

    void discover() {
        for (const auto& entry : node_->get_topic_names_and_types()) {
            const auto& topic = entry.first;
            if (!topics_to_record.count(topic) || subscriptions_.count(topic) || entry.second.size() != 1)
                continue;
            auto type = entry.second.front();
            auto qos = rclcpp::QoS(topic == "/camera/camera/imu" ? 4096 : 128);
            if (topic == "/tf_static") qos.transient_local();
            else {
                for (auto& info : node_->get_publishers_info_by_topic(topic))
                    if (info.qos_profile().reliability() == rclcpp::ReliabilityPolicy::BestEffort)
                        qos.best_effort();
            }
            try {
                subscriptions_[topic] = node_->create_generic_subscription(topic, type, qos,
                    [this, topic, type](std::shared_ptr<rclcpp::SerializedMessage> data) {
                        writer_->write(data, topic, type, node_->now());
                    });
            } catch (const std::exception& e) {
                RCLCPP_WARN_ONCE(node_->get_logger(), "Recorder %s: %s", topic.c_str(), e.what());
            }
        }
    }

    void finish() {
        stop_ = true;
        if (thread_.joinable()) thread_.join();
        subscriptions_.clear();
        writer_.reset();  // Flush the storage plugin and write metadata.yaml before auditing.
    }
public:
    explicit Recorder(const fs::path& path) : path_(path),
        node_(std::make_shared<rclcpp::Node>("tinynav_web_record", rclcpp::NodeOptions().use_global_arguments(false))),
        writer_(std::make_unique<rosbag2_cpp::Writer>()) {
        rosbag2_storage::StorageOptions storage;
        storage.uri = path_.string();
        storage.storage_id = "sqlite3";
        writer_->open(storage);
        discover();
        discovery_ = node_->create_wall_timer(std::chrono::milliseconds(250), [this]{ discover(); });
        executor_.add_node(node_);
        thread_ = std::thread([this] {
            try {
                while (!stop_ && rclcpp::ok()) executor_.spin_once(std::chrono::milliseconds(20));
            } catch (const std::exception& e) { error_ = e.what(); }
        });
    }
    ~Recorder() { finish(); }
    void stop() {
        finish();
        if (!error_.empty()) throw Error(500, "Recording failed: " + error_);
        if (fs::is_symlink(path_)) throw Error(400, "Invalid recording directory");
        for (const auto& file : fs::directory_iterator(path_)) {
            if (file.is_symlink() || file.path().extension() != ".db3") continue;
            auto report = encode(imu_report(file.path()));
            if (fs::is_symlink(path_ / "imu_quality.json") ||
                !(std::ofstream(path_ / "imu_quality.json") << report))
                throw Error(500, "Cannot write IMU quality report");
        }
    }
};

void Bridge::record(const fs::path& path) { recorder_ = std::make_shared<Recorder>(path); }
void Bridge::stop_recording() {
    auto current = std::move(recorder_);
    if (current) current->stop();
}
}  // namespace tinynav::web
