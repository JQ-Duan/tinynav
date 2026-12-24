#include "web/internal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <unistd.h>

namespace tinynav::web {
namespace {
std::string timestamped(const std::string& prefix) {
    auto now = std::time(nullptr);
    std::tm wall{};
    localtime_r(&now, &wall);
    std::ostringstream text;
    text << prefix << std::put_time(&wall, "_%Y_%m_%d_%H_%M_%S");
    return text.str();
}

fs::path new_path(const fs::path& dir, const std::string& prefix) {
    auto base = timestamped(prefix);
    auto out = child(dir, base);
    for (int n = 1; fs::exists(out); ++n) out = child(dir, base + "_" + std::to_string(n));
    return out;
}

void require_motion(bool enabled) {
    if (!enabled) throw Error(403, "Motion commands disabled");
}

Value array_of(const Value& object) {
    Value list(Json::arrayValue);
    for (const auto& item : object) list.append(item);
    return list;
}
}  // namespace

App::App(Config config) : config_(std::move(config)), bridge_(data_) {
    if (config_.root.empty()) throw std::invalid_argument("Missing TinyNav data directory");
    root_ = fs::absolute(config_.root);
    fs::create_directories(root_);
    root_ = fs::canonical(root_);
    for (auto name : {"maps", "rosbags"}) fs::create_directories(child(root_, name));
    mode_ = std::getenv("TINYNAV_SENSOR") ? std::getenv("TINYNAV_SENSOR") : "zed";
    if (!config_.initial_map.empty()) {
        active_ = fs::canonical(config_.initial_map);
        if (!has_db(active_)) throw std::invalid_argument("Missing initial C++ map");
    } else if (fs::exists(root_ / "map")) {
        auto target = fs::canonical(root_ / "map");
        if ((target == root_ / "map" || target.parent_path() == root_ / "maps") && has_db(target))
            active_ = target;
    }
    for (const auto& bag : fs::directory_iterator(root_ / "rosbags")) {
        if (bag.path().filename().string()[0] != '.' &&
            (bag_.empty() || modified(bag.path()) > modified(bag_)) &&
            inspect_bag(bag.path(), config_.require_depth).ready()) bag_ = bag.path();
    }
    bridge_.active(false);
    bridge_.paused(false);
    if (!config_.initial_map.empty()) nodes(true);
}

App::~App() {
    if (worker_.valid()) worker_.wait();
    try {
        if (active_nav_) clear_goal();
        if (worker_.valid()) update();
        if (operator_) bridge_.velocity(0, 0, 0);
        if (!recording_.empty()) bridge_.stop_recording();
    } catch (const std::exception&) {
        // The ROS context may have already shut down.
    }
}

void App::tick() {
    std::unique_lock guard(lock_, std::try_to_lock);
    if (!guard.owns_lock()) return;
    try { update(); service(); }
    catch (const std::exception&) {
        // A ROS shutdown may race the final navigation notification.
    }
}

void App::service() {
    std::vector<std::string> commands;
    {
        std::lock_guard guard(data_.lock);
        commands.swap(data_.commands);
    }
    for (const auto& cmd : commands) {
        try {
            if (cmd == "realsense_bag_record")
                recording(recording_.empty() ? "start" : "stop");
            else if (cmd == "rosbag_build_map")
                build(Value(Json::objectValue));
            else if (cmd == "navigation") {
                // Enable or disable localization, never choose a motion target.
                if (!recording_.empty() || !building_.empty()) throw Error(409, "Device busy");
                navigate(enabled_ ? "disable" : "enable", Value(Json::objectValue));
            }
            service_error_.clear();
        } catch (const std::exception& e) {
            service_error_ = e.what();
        }
    }
    const std::string state = !recording_.empty() ? "realsense_bag_record" :
                              !building_.empty() ? "rosbag_build_map" :
                              enabled_ ? "navigation" : "idle";
    if (!commands.empty() || state != last_state_ || Clock::now() - state_at_ >= std::chrono::seconds(1)) {
        bridge_.publish_state(state);
        last_state_ = state;
        state_at_ = Clock::now();
    }
}

void App::update() {
    if (worker_.valid() && worker_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        try {
            worker_.get();
            select(building_);
            std::lock_guard guard(data_.lock);
            data_.percent = 100;
        } catch (const std::exception& e) {
            failure_ = e.what();
        }
        building_.clear();
    }
    bool done, ready;
    {
        std::lock_guard guard(data_.lock);
        ready = data_.planning["localized"].asBool();
        done = data_.completed != completed_;
        completed_ = data_.completed;
    }
    if (active_nav_ && done && pending_.isNull()) clear_goal(true);
    if (active_nav_ && !pending_.isNull() && !paused_ && ready) {
        bridge_.goals(pending_);
        bridge_.active(true);
        pending_ = Value();
    }
}

void App::clear_goal(bool completed) {
    bridge_.active(false);
    bridge_.goals(Value(Json::objectValue));
    bridge_.paused(false);
    active_nav_ = paused_ = false;
    pending_ = Value();
    std::lock_guard guard(data_.lock);
    data_.planning["nav_target_pose"] = Value();
    if (!completed) data_.progress = Value();
}

void App::nodes(bool enable) {
    if (enable && !has_db(active_)) throw Error(409, "Select a map first");
    clear_goal();
    if (operator_) {
        bridge_.velocity(0, 0, 0);
        operator_ = nullptr;
    }
    {
        std::lock_guard guard(data_.lock);
        data_.reset_map();
    }
    bridge_.map(enable ? active_ : fs::path{});
    enabled_ = enable;
}

void App::select(const fs::path& map) {
    if (!has_db(map)) throw Error(404, "Map database unavailable");
    // Validate the projection before changing the active link. Never overwrite a physical directory.
    map_request(map, false, false);
    const auto link = root_ / "map";
    if (!fs::is_symlink(link) && fs::exists(link))
        throw Error(409, "Refusing to replace an existing map directory");
    const auto tmp = new_path(root_, "map_link");
    fs::create_directory_symlink(map.lexically_relative(root_), tmp);
    std::error_code ec;
    fs::rename(tmp, link, ec);
    if (ec) {
        fs::remove(tmp);
        throw Error(500, "Map selection failed");
    }
    active_ = map;
    failure_.clear();
    if (enabled_) nodes(true);
}

Value App::status() {
    const bool recording = !recording_.empty(), building = !building_.empty();
    const bool failed = !failure_.empty() && !recording && !building && !active_nav_;
    Value v;
    v["online"] = true;
    v["rawState"] = recording ? "realsense_bag_record" : building ? "rosbag_build_map" :
                    active_nav_ ? "navigation" : "idle";
    v["bagStatus"] = recording ? "recording" : "idle";
    const auto bag = recording ? BagStatus{} : inspect_bag(bag_, config_.require_depth);
    v["bagFileReady"] = bag.ready() && bag_error_.empty();
    v["bagError"] = bag_error_.empty() ? bag.error : bag_error_;
    v["serviceError"] = service_error_;
    v["mapStatus"] = building ? "building" : failed ? "failed" : has_db(active_) ? "success" : "idle";
    v["mapError"] = failure_;
    v["navStatus"] = active_nav_ ? "navigating" : "idle";
    v["navNodesRunning"] = enabled_;
    v["navPaused"] = paused_;
    v["navActive"] = active_nav_;
    v["motionEnabled"] = config_.enable_motion;
    v["sensorMode"] = mode_;
    std::lock_guard guard(data_.lock);
    v["mappingPercent"] = data_.percent;
    v["battery"] = data_.battery;
    v["navigation"] = data_.nav;
    v["perceptionRunning"] = Clock::now() - data_.last_pose < std::chrono::seconds(3);
    v["planningRunning"] = Clock::now() - data_.last_plan < std::chrono::seconds(3);
    return v;
}

Value App::recording(const std::string& command) {
    if (command == "status") {
        auto v = status();
        v["status"] = v["bagStatus"];
        v["bagPath"] = (recording_.empty() ? bag_ : recording_).string();
        return v;
    }
    if (command == "start") {
        if (!recording_.empty() || !building_.empty() || active_nav_) throw Error(409, "Device busy");
        auto path = new_path(root_ / "rosbags", "bag");
        bridge_.record(path);
        recording_ = path;
        failure_.clear();
        bag_error_.clear();
    } else if (command == "stop") {
        if (recording_.empty()) throw Error(409, "Not recording");
        bag_ = recording_;
        recording_.clear();
        try {
            bridge_.stop_recording();
            auto check = inspect_bag(bag_, config_.require_depth);
            if (!check.ready()) throw Error(422, check.error);
        } catch (const std::exception& e) {
            bag_error_ = e.what();
            throw;
        }
    } else throw Error(404, "Unknown bag operation");
    return ok();
}

Value App::build(const Value& request) {
    if (!config_.build) throw Error(503, "Mapping not configured");
    if (!building_.empty() || active_nav_ || !recording_.empty()) throw Error(409, "Device busy");
    auto input = bag_;
    if (!request["bag_name"].isNull()) {
        if (!request["bag_name"].isString()) throw Error(422, "Expected a bag name");
        input = child(root_ / "rosbags", request["bag_name"].asString());
    }
    if (input.empty()) throw Error(400, "Select a recorded bag");
    auto check = inspect_bag(input, config_.require_depth);
    if (!check.ready()) throw Error(400, check.error);
    if (input == bag_ && !bag_error_.empty()) throw Error(400, bag_error_);
    bag_error_.clear();
    if (enabled_) nodes(false);
    auto output = new_path(root_ / "maps", "map");
    {
        std::lock_guard guard(data_.lock);
        data_.percent = 0;
    }
    worker_ = std::async(std::launch::async, config_.build, input.string(), output.string());
    building_ = output;
    bag_ = input;
    failure_.clear();
    auto v = ok();
    v["map_name"] = output.filename().string();
    return v;
}

Value App::navigate(const std::string& cmd, const Value& body) {
    auto response = ok();
    if (cmd == "disable" || cmd == "restart") {
        if (!enabled_) throw Error(409, "Nav nodes not running");
        nodes(false);
        if (cmd == "restart") nodes(true);
    } else if (cmd == "cancel") {
        if (!active_nav_) throw Error(409, "Not navigating");
        clear_goal();
    } else if (cmd == "pause" || cmd == "resume") {
        if (!active_nav_) throw Error(409, "Not navigating");
        paused_ = cmd == "pause";
        bridge_.paused(paused_);
    } else if (cmd == "enable") {
        if (enabled_ || !building_.empty()) throw Error(409, "Already enabled or building a map");
        nodes(true);
    } else if (cmd == "manual-target") {
        if (active_nav_) throw Error(409, "Cancel active navigation first");
        {
            std::lock_guard guard(data_.lock);
            if (data_.planning["odom_pose"].isNull()) throw Error(409, "Odometry not ready");
        }
        const double x = number(body["x"]), y = number(body["y"]), z = number(body["z"]);
        bridge_.manual(x, y, z);  // Preview only. This does not enable the controller.
        response["target"] = point(x, y);
        response["target"]["z"] = z;
    } else if (cmd == "go-to-poi" || cmd == "send-pois") {
        if (!recording_.empty() || !building_.empty()) throw Error(409, "Device busy");
        Value ids;
        if (cmd == "go-to-poi") {
            if (active_nav_) throw Error(409, "Already navigating");
            ids.append(body["poi_id"]);
            response["poi_id"] = body["poi_id"];
        } else ids = body["poi_ids"];
        if (!ids.isArray()) throw Error(422, "Expected POI list");
        if (ids.empty()) { clear_goal(); return response; }
        require_motion(config_.enable_motion);
        if (operator_ && Clock::now() - last_cmd_ < std::chrono::milliseconds(500))
            throw Error(409, "Teleop is active");
        auto pois = read_pois(active_);
        Value queue(Json::objectValue);
        for (const auto& id : ids) {
            if (!id.isInt() || id.asInt() < 0) throw Error(422, "Expected a POI id");
            auto key = std::to_string(id.asInt());
            if (!pois.isMember(key)) throw Error(404, "Unknown POI");
            queue[std::to_string(queue.size())] = pois[key];
        }
        if (!enabled_ && cmd == "go-to-poi") nodes(true);
        {
            std::lock_guard guard(data_.lock);
            if (cmd == "send-pois" && !data_.planning["localized"].asBool())
                throw Error(409, "Not localized");
            data_.progress = Value();
        }
        if (active_nav_) clear_goal();
        // A single POI may start localization. Wait for readiness of this exact
        // map before publishing a goal, even if the HTTP client disconnects.
        pending_ = std::move(queue);
        active_nav_ = true;
        update();
    } else throw Error(404, "Unknown navigation command");
    return response;
}

Response App::route(const std::string& method, const std::vector<std::string>& p,
                    const std::string& payload) {
    const bool get = method == "GET", post = method == "POST", del = method == "DELETE";
    if (!get && !post && !del) throw Error(405, "Unsupported method");
    const std::string a = p.empty() ? "" : p[0], b = p.size() > 1 ? p[1] : "";
    const Value body = post && !payload.empty() ? parse(payload) : Value(Json::objectValue);
    auto json = [](const Value& v){return Response{encode(v)};};
    std::lock_guard guard(lock_);
    update();
    Value out;
    if (get && a == "device" && p.size() == 2) {
        if (b == "info") {
            char host[256]{};
            ::gethostname(host, sizeof(host) - 1);
            out["deviceId"] = host;
            out["firmwareVersion"] = "0.1.0";
            out["capabilities"].append("bag_record");
            if (config_.build) out["capabilities"].append("map_build");
            out["capabilities"].append("navigation");
        } else if (b == "sysinfo") out = sysinfo(root_);
        else if (b == "status") out = status();
        else throw Error(404, "Unknown device request");
    } else if (get && a == "sensor" && p.size() == 2) {
        if (b == "mode") out["mode"] = mode_;
        else if (b == "image-topics") {
            for (const auto& topic : topics(mode_)) out["topics"].append(topic);
        } else throw Error(404, "Unknown sensor request");
    } else if (a == "bag" && p.size() == 2 && ((b == "status" && get) || (b != "status" && post))) {
        out = recording(b);
    } else if (a == "nav") {
        if (get && p.size() == 2 && b == "status") {
            out = status(); out["status"] = out["navStatus"];
        } else if (post && p.size() == 3 && b == "nodes" && (p[2] == "enable" || p[2] == "disable"))
            out = navigate(p[2], body);
        else if (post && p.size() == 2 && b != "enable" && b != "disable") out = navigate(b, body);
        else throw Error(404, "Unknown nav request");
    } else if (a == "files" && (b == "bags" || b == "maps")) {
        auto dir = root_ / (b == "maps" ? "maps" : "rosbags");
        if (get && p.size() == 2)
            out = files(dir, b == "bags" ? recording_ : building_, b == "bags", config_.require_depth);
        else if (del && p.size() == 3) {
            auto path = child(dir, p[2]);
            if (!building_.empty() || !recording_.empty() || active_nav_) throw Error(409, "Device busy");
            if (!fs::is_directory(path)) throw Error(404, "Missing entry");
            if (path == active_ && enabled_) throw Error(409, "Disable navigation first");
            // Move out of the visible collection; allow recovery from accidental deletion.
            auto trash = child(root_, "trash");
            fs::create_directories(trash);
            const bool linked = fs::is_symlink(root_ / "map") && fs::weakly_canonical(root_ / "map") == path;
            fs::rename(path, new_path(trash, p[2]));
            if (linked) fs::remove(root_ / "map");
            if (path == active_) {
                active_.clear();
            }
            if (path == bag_) {
                bag_.clear();
                bag_error_.clear();
            }
            out = ok(); out["deleted"] = p[2];
        } else throw Error(404, "Unknown file request");
    } else if (a == "map" && p.size() == 2 && b == "build" && post) out = build(body);
    else if (a == "map" && p.size() == 3 && b == "set-active" && post) {
        if (active_nav_ || !building_.empty()) throw Error(409, "Device busy");
        select(child(root_ / "maps", p[2]));
        out = ok(); out["active"] = p[2];
    } else if (a == "map" && p.size() == 2 && get && (b == "current" || b == "image")) {
        return map_request(active_, false, b == "image");
    } else if (a == "map" && b == "preview" && p.size() >= 3) {
        auto dir = child(root_ / "maps", p[2]);
        if (dir == building_) throw Error(409, "Map building");
        if (get && (p.size() == 3 || (p.size() == 4 && p[3] == "image")))
            return map_request(dir, true, p.size() == 4);
        if (p.size() == 4 && p[3] == "pois" && post) out = edit_poi(dir, true, body, "");
        else if (p.size() == 5 && p[3] == "pois" && del) out = edit_poi(dir, true, body, p[4]);
        else throw Error(404, "Unknown map request");
    } else if (a == "map" && b == "pois" && p.size() == 2 && (get || post)) {
        if (get) out["pois"] = active_.empty() ? Value(Json::arrayValue) : array_of(read_pois(active_));
        else out = edit_poi(active_, false, body, "");
    } else if (a == "poi" && p.size() == 2 && del) out = edit_poi(active_, false, body, b);
    else if (post && a == "action" && p.size() == 2 && b == "command") {
        if (body["command"] != "sit" && body["command"] != "stand") throw Error(400, "Invalid command");
        require_motion(config_.enable_motion);
        if (active_nav_) throw Error(409, "Cancel navigation first");
        bridge_.action(body["command"].asString());
        out = ok(); out["command"] = body["command"];
    } else if (get) return asset(config_.site, p);
    else throw Error(404, "Unknown request");
    return json(out);
}

std::string App::snapshot(const std::string& stream) {
    std::lock_guard guard(lock_);
    update();
    if (stream == "status") return encode(status());
    if (stream == "map-update") {
        if (!has_db(active_)) return {};
        Value event;
        event["event"] = "map_updated";
        event["timestamp"] = modified(active_ / "map.sqlite3");
        event["map"] = active_.filename().string();
        return encode(event);
    }
    std::lock_guard lock(data_.lock);
    const auto& v = stream == "planning" ? data_.planning : stream == "pose" ? data_.pose : data_.progress;
    return v.isNull() ? "" : encode(v);
}

std::shared_ptr<Preview> App::preview(const std::string& topic, const std::string& quality) {
    auto available = topics(mode_);
    if (std::find(available.begin(), available.end(), topic) == available.end() ||
        (!quality.empty() && quality != "default" && quality != "high"))
        throw Error(400, "Unsupported preview");
    return bridge_.preview(topic, quality == "high");
}

void App::teleop(const void* owner, const Value& msg) {
    require_motion(config_.enable_motion);
    std::lock_guard guard(lock_);
    double x = number(msg.get("linear_x", 0.)), y = number(msg.get("linear_y", 0.));
    double yaw = number(msg.get("angular_z", 0.));
    if (active_nav_ || !building_.empty()) throw Error(409, "Teleop unavailable");
    if (operator_ && operator_ != owner && Clock::now() - last_cmd_ < std::chrono::milliseconds(500))
        throw Error(409, "Teleop already in use");
    if (std::abs(x) > .5 || std::abs(y) > .5 || std::abs(yaw) > 1) throw Error(422, "Invalid velocity");
    bridge_.velocity(x, y, yaw);
    operator_ = x || y || yaw ? owner : nullptr;
    last_cmd_ = Clock::now();
}

void App::release(const void* owner) {
    std::lock_guard guard(lock_);
    if (operator_ != owner) return;
    operator_ = nullptr;
    if (!active_nav_) {
        try { bridge_.velocity(0, 0, 0); } catch (const std::exception&) {}
    }
}
}  // namespace tinynav::web
