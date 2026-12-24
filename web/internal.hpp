#pragma once

#include "web/server.hpp"

#include <json/json.h>
#include <chrono>
#include <filesystem>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace tinynav::web {
namespace fs = std::filesystem;
using Value = Json::Value;
using Clock = std::chrono::steady_clock;

struct Error : std::runtime_error {
    int status;
    Error(int code, const std::string& detail) : std::runtime_error(detail), status(code) {}
};

struct Response {
    std::string body;
    std::string type{"application/json; charset=utf-8"};
};
Value parse(const std::string& body);
std::string encode(const Value& data);
Value ok();
Value point(double x, double y);
double number(const Value& v);

struct Telemetry {
    std::mutex lock;
    Value planning, pose, progress, battery, nav;
    std::vector<std::string> commands;
    Clock::time_point last_pose{}, last_plan{};
    std::uint64_t completed{};
    double percent{};
    Telemetry();
    void reset_map();
};

struct Preview {
    std::mutex lock;
    std::string jpeg;
    std::shared_ptr<void> subscription;
};

class Bridge {
public:
    explicit Bridge(Telemetry& state);
    ~Bridge();
    void map(const fs::path& dir);
    void publish_state(const std::string& state);
    void goals(const Value& pois);
    void active(bool value);
    void paused(bool value);
    void manual(double x, double y, double z);
    void action(const std::string& cmd);
    void velocity(double x, double y, double z);
    void record(const fs::path& path);
    void stop_recording();
    std::shared_ptr<Preview> preview(const std::string& topic, bool high);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::shared_ptr<class Recorder> recorder_;
};

std::vector<std::string> topics(const std::string& mode);
Value sysinfo(const fs::path& root);
double modified(const fs::path& file);
fs::path child(const fs::path& dir, const std::string& name);
bool has_db(const fs::path& dir);
struct BagStatus {
    bool nonempty{};
    std::string error;
    bool ready() const { return nonempty && error.empty(); }
};
BagStatus inspect_bag(const fs::path& dir, bool require_depth);
Value files(const fs::path& dir, const fs::path& excluded, bool bags, bool require_depth);
Value read_pois(const fs::path& dir);
Response map_request(const fs::path& dir, bool named, bool image);
Value edit_poi(const fs::path& dir, bool snap, const Value& body, const std::string& remove_id);
Response asset(const fs::path& site, const std::vector<std::string>& components);

class App {
public:
    explicit App(Config config);
    ~App();
    void tick();
    Response route(const std::string& method, const std::vector<std::string>& path,
                   const std::string& body);
    std::string snapshot(const std::string& stream);
    std::shared_ptr<Preview> preview(const std::string& topic, const std::string& quality);
    void teleop(const void* owner, const Value& message);
    void release(const void* owner);
private:
    void update();
    void service();
    void clear_goal(bool completed = false);
    void nodes(bool enabled);
    void select(const fs::path& map);
    Value status();
    Value navigate(const std::string& command, const Value& body);
    Value recording(const std::string& command);
    Value build(const Value& request);
    Config config_;
    Telemetry data_;
    Bridge bridge_;
    std::mutex lock_;
    fs::path root_, active_, bag_, recording_, building_;
    std::string mode_, failure_, bag_error_, service_error_, last_state_;
    Clock::time_point state_at_{};
    bool enabled_{}, paused_{}, active_nav_{};
    std::uint64_t completed_{};
    Value pending_;
    std::future<void> worker_;
    const void* operator_{};
    Clock::time_point last_cmd_{};
};
}  // namespace tinynav::web
