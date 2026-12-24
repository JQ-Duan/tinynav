#include "backend/navigation.hpp"
#include "backend/ros_output.hpp"
#include "backend/route.hpp"

#include <geometry_msgs/msg/twist.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <json/json.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <map>

namespace tinynav::backend {
namespace {

using namespace std::chrono_literals;
using Bool = std_msgs::msg::Bool;
using String = std_msgs::msg::String;
using Twist = geometry_msgs::msg::Twist;
using CameraInfo = sensor_msgs::msg::CameraInfo;
using Stamp = std::int64_t;

double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

Stamp ns(const Header& h) {
    if (h.stamp.nanosec >= 1'000'000'000)
        throw std::invalid_argument("Invalid sensor timestamp");
    return Stamp(h.stamp.sec) * 1'000'000'000 + h.stamp.nanosec;
}

struct Sample {
    Pose pose;
    Stamp stamp;
    double received;
};

String text(std::string data) {
    String msg;
    msg.data = std::move(data);
    return msg;
}

Header header(const rclcpp::Time& stamp, const std::string& frame) {
    Header result;
    result.stamp = stamp;
    result.frame_id = frame;
    return result;
}

cv::Mat decode_depth(const Image& image, const CameraInfo& info) {
    if (!image.width || !image.height || image.height != info.height || image.width != info.width ||
        image.height > 16384 || image.width > 16384 || image.encoding != "32FC1" ||
        image.step < image.width * sizeof(float) ||
        image.data.size() != std::size_t(image.step) * image.height)
        throw std::invalid_argument("Invalid registered float depth image");
    cv::Mat data(image.height, image.width, CV_32F);
    const std::uint16_t one = 1;
    const bool big = *reinterpret_cast<const uchar*>(&one) == 0;
    for (int i = 0; i < data.rows; ++i) {
        auto* row = data.ptr<uchar>(i);
        std::memcpy(row, image.data.data() + std::size_t(i) * image.step, image.width * 4);
        if (big != bool(image.is_bigendian))
            for (int j = 0; j < data.cols; ++j)
                std::reverse(row + 4*j, row + 4*j + 4);
    }
    return data;
}

}  // namespace

// Subscriptions and timers share the node's mutually exclusive callback group.
// The route worker only sees a read-only grid and copies of the two endpoints.
struct Navigation::Impl {
    Navigation& node;
    const bool enable_motion;
    Robot robot;
    LocalPlanner planner;
    Controller controller;
    Visualization visualization;

    std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions;
    rclcpp::Publisher<Twist>::SharedPtr commands;
    rclcpp::Publisher<Path>::SharedPtr trajectory, global;
    rclcpp::Publisher<Odom>::SharedPtr target, current, poi, change;
    rclcpp::Publisher<Bool>::SharedPtr done;
    rclcpp::Publisher<String>::SharedPtr progress, status;
    rclcpp::TimerBase::SharedPtr timer, control;

    bool active{}, paused{}, tracking{};
    double tracking_at{};
    std::optional<CameraInfo> info;
    std::optional<Sample> odom, alignment, visual;
    std::map<Stamp, Image::ConstSharedPtr> images;
    std::map<Stamp, Odom::ConstSharedPtr> poses;
    std::shared_ptr<const maps::NavigationMap> map;
    std::string map_path, last_status, load_error;
    Route goals, path;
    std::size_t goal_index{}, generation{}, job_generation{};
    std::future<Route> job;
    LegProgress leg;
    std::optional<Point> local_target;
    bool manual{};

    Impl(Navigation& owner, const Config& cfg)
        : node(owner), enable_motion(cfg.enable_motion), robot(robot_specs(cfg.robot)),
          planner(robot), controller(robot), visualization(node) {
        if (enable_motion) commands = node.create_publisher<Twist>("/cmd_vel", 10);
        trajectory = node.create_publisher<Path>("/planning/trajectory_path", 10);
        global = node.create_publisher<Path>("/mapping/global_plan", 10);
        target = node.create_publisher<Odom>("/control/target_pose", 10);
        current = node.create_publisher<Odom>("/mapping/current_pose_in_map", 10);
        poi = node.create_publisher<Odom>("/mapping/poi", 10);
        change = node.create_publisher<Odom>("/mapping/poi_change", 10);
        done = node.create_publisher<Bool>("/mapping/nav_done", 10);
        progress = node.create_publisher<String>("/mapping/nav_progress", 10);
        const auto latched = rclcpp::QoS(1).transient_local();
        status = node.create_publisher<String>("/tinynav/navigation_status", latched);
        const auto sensor = rclcpp::SensorDataQoS().keep_last(10);
        subscribe<CameraInfo>("/slam/camera_info", sensor, [this](auto m) {
            if (info && (info->width != m->width || info->height != m->height || info->k != m->k))
                lose_tracking();
            info = *m;
        });
        subscribe<Image>("/slam/depth", sensor, [this](auto m) { collect(images, m); });
        subscribe<Odom>("/slam/odometry_visual", sensor, [this](auto m) { collect(poses, m); });
        subscribe<Odom>("/slam/odometry", sensor, [this](auto m) { sample(odom, *m); });
        subscribe<Odom>("/tinynav/map_from_world", sensor, [this](auto m) {
            if (map && m->child_frame_id == map_path) sample(alignment, *m);
        });
        subscribe<Bool>("/tinynav/tracking", sensor, [this](auto m) {
            tracking_at = steady_now();
            tracking = m->data;
            if (!tracking) lose_tracking();
        });
        subscribe<String>("/tinynav/map_path", latched, [this](auto m) { load(m->data); });
        subscribe<String>("/mapping/cmd_pois", 10, [this](auto m) {
            clear_goals();
            goals = parse_pois(m->data);
            if (goals.empty()) {
                active = false;
                announce("cancelled");
            } else if (!map) {
                clear_goals();
                active = false;
                announce("error", "No active map");
            }
        });
        subscribe<Bool>("/nav/active", latched, [this](auto m) {
            if (!m->data) clear_goals();
            active = m->data;
        });
        subscribe<Bool>("/nav/paused", latched, [this](auto m) {
            paused = m->data;
            stop();
        });
        subscribe<Odom>("/control/target_pose", 10, [this](auto m) {
            // An external manual target renders a preview only. Never let
            // this topic replace a POI target while motion is active.
            if (m->child_frame_id == "tinynav_route" || active || !goals.empty()) return;
            const auto& p = m->pose.pose.position;
            const Point value(p.x, p.y, p.z);
            if (!cv::checkRange(value)) throw std::invalid_argument("Invalid manual target");
            local_target = value;
            manual = true;
        });
        timer = node.create_wall_timer(500ms, [this] { guarded([this] { navigate(); }); });
        control = node.create_wall_timer(83333us, [this] { guarded([this] { drive(); }); });
        announce("idle");
    }

    ~Impl() {
        // Main normally stops the executor before destroying the node.
        try { stop(); } catch (...) {}
    }

    template<class Message, class Handler>
    void subscribe(const char* topic, const rclcpp::QoS& qos, Handler handler) {
        subscriptions.push_back(node.create_subscription<Message>(
            topic, qos, [this, handler](typename Message::ConstSharedPtr m) {
                guarded([&] { handler(m); });
            }));
    }

    template<class Handler>
    void guarded(Handler handler) {
        try {
            handler();
        } catch (const std::exception& error) {
            lose_tracking();
            RCLCPP_ERROR(node.get_logger(), "Navigation input rejected: %s", error.what());
            announce("error", error.what());
        }
    }

    bool timely(Stamp stamp, double limit) const {
        if (!enable_motion) return true;
        const double age = (node.now().nanoseconds() - static_cast<long double>(stamp)) * 1e-9;
        return stamp > 0 && age >= -0.1 && age <= limit;
    }

    bool fresh(const std::optional<Sample>& s, double limit) const {
        return s && steady_now() - s->received <= limit && timely(s->stamp, limit);
    }

    bool ready() const {
        return map && tracking && steady_now() - tracking_at <= 0.8 &&
               fresh(visual, 0.8) && fresh(odom, 0.5) && fresh(alignment, 5.0);
    }

    void announce(const std::string& state, const std::string& detail = {}) {
        Json::Value value;
        value["map_path"] = map_path;
        value["state"] = state;
        value["ready"] = ready();
        value["detail"] = detail;
        Json::StreamWriterBuilder writer;
        writer["indentation"] = "";
        auto result = Json::writeString(writer, value);
        if (result != last_status) {
            status->publish(text(result));
            last_status = std::move(result);
        }
    }

    void stop() {
        controller.stop();
        if (commands && active) commands->publish(Twist());
    }

    void invalidate_path() {
        stop();
        path.clear();
        local_target.reset();
        manual = false;
        ++generation;
        trajectory->publish(path_message({}, header(node.now(), "world")));
        global->publish(path_message({}, header(node.now(), "map")));
    }

    void clear_goals() {
        invalidate_path();
        goals.clear();
        goal_index = 0;
        leg = {};
        change->publish(odometry(Pose::Identity(), header(node.now(), "world"), "map"));
    }

    void lose_tracking() {
        tracking = false;
        visual.reset();
        odom.reset();
        alignment.reset();
        poses.clear();
        images.clear();
        planner = LocalPlanner(robot);
        invalidate_path();
    }

    void load(const std::string& directory) {
        if (directory == map_path && map) return;
        clear_goals();
        active = false;
        map_path.clear();
        map.reset();
        alignment.reset();
        load_error.clear();
        if (directory.empty()) {
            announce("idle");
            return;
        }
        announce("loading");
        try {
            maps::MapStore store(std::filesystem::path(directory) / "map.sqlite3");
            map = std::make_shared<maps::NavigationMap>(maps::load_navigation_map(store));
            map_path = std::filesystem::canonical(directory).string();
            announce("waiting");
        } catch (const std::exception& e) {
            load_error = e.what();
            RCLCPP_ERROR(node.get_logger(), "Cannot load navigation map: %s", e.what());
            announce("error", load_error);
        }
    }

    void sample(std::optional<Sample>& dest, const Odom& msg) {
        const auto stamp = ns(msg.header);
        if (dest && stamp <= dest->stamp) return;
        dest = Sample{decode_pose(msg), stamp, steady_now()};
    }

    template<class T>
    void collect(std::map<Stamp, T>& pending, const T& message) {
        if (!info) return;
        const Stamp t = ns(message->header);
        if ((visual && t <= visual->stamp) || !timely(t, 0.8)) return;
        pending.emplace(t, message);
        if (pending.size() > 10) pending.erase(pending.begin());
        if (!images.count(t) || !poses.count(t)) return;
        const auto image = images.at(t);
        const auto pose = poses.at(t);
        images.erase(images.begin(), images.upper_bound(t));
        poses.erase(poses.begin(), poses.upper_bound(t));
        const auto camera = decode_pose(*pose);
        const auto depth = decode_depth(*image, *info);
        const cv::Matx33d K(info->k.data());
        if (!planner.update(depth, K, camera)) {
            visual.reset();
            invalidate_path();
            return;
        }
        visual = Sample{camera, t, steady_now()};
        auto h = pose->header;
        h.frame_id = "world";
        visualization.publish_grid(planner, camera, h);
        if (!local_target || (!manual && (!active || paused || !ready()))) {
            stop();
            return;
        }
        const auto path_local = planner.plan(camera, *local_target);
        trajectory->publish(path_message(path_local, h));
        if (!manual && !path_local.empty()) controller.set_path(path_local, steady_now());
        else stop();
    }

    bool has_plan() const {
        return !path.empty() || (local_target && !manual) ||
               (job.valid() && generation == job_generation);
    }

    void drive() {
        if (!active || !commands) return;
        if (!ready()) {
            if (has_plan()) invalidate_path();
            else stop();
            return;
        }
        if (paused || manual || !local_target || goal_index >= goals.size()) {
            stop();
            return;
        }
        // Apply controller limits and stale-path checks from the wall timer,
        // independent of how often the depth callback has refreshed the path.
        const auto speed = controller.command(steady_now());
        Twist cmd;
        cmd.linear.x = speed.linear;
        cmd.angular.z = speed.yaw;
        commands->publish(cmd);
    }

    void navigate() {
        if (!ready()) {
            if (has_plan()) invalidate_path();
            if (!load_error.empty()) announce("error", load_error);
            else announce(map ? "waiting" : "idle");
            return;
        }
        const auto now = node.now();
        const auto in_map = alignment->pose * odom->pose;
        const auto world_from_map = alignment->pose.inv();
        const auto pos = in_map.translation();
        current->publish(odometry(in_map, header(now, "map"), "camera"));
        visualization.publish_transform(world_from_map, header(now, "world"));
        if (!active || paused || goal_index >= goals.size()) {
            announce(paused ? "paused" : "ready");
            return;
        }
        const auto goal = goals[goal_index];
        poi->publish(odometry(Pose(cv::Matx33d::eye(), goal), header(now, "map"), "poi"));
        if (reached(pos, goal)) {
            progress->publish(text(leg.message(goal_index, 0, true)));
            invalidate_path();
            ++goal_index;
            leg = {};
            change->publish(odometry(Pose::Identity(), header(now, "world"), "map"));
            if (goal_index == goals.size()) {
                active = false;
                goals.clear();
                Bool signal;
                signal.data = true;
                done->publish(signal);
                announce("done");
            }
            return;
        }
        if (job.valid()) {
            if (job.wait_for(0ms) != std::future_status::ready) return;
            auto result = job.get();
            if (generation == job_generation) {
                path = std::move(result);
                if (path.empty()) {
                    invalidate_path();
                    announce("blocked", "No traversable global path");
                    return;
                }
            }
        }
        if (!path.empty() && sample_path(path, pos).lateral_error > 0.5) invalidate_path();
        if (path.empty()) {
            job_generation = generation;
            job = std::async(std::launch::async, [grid = map, pos, goal] {
                return global_plan(*grid, pos, goal);
            });
            announce("planning");
            return;
        }
        const auto next = sample_path(path, pos);
        leg.update(next.remaining, steady_now());
        progress->publish(text(leg.message(goal_index, next.remaining)));
        Trajectory full;
        full.reserve(path.size());
        for (const auto& point : path) full.emplace_back(cv::Matx33d::eye(), point);
        global->publish(path_message(full, header(now, "map")));
        local_target = world_from_map * next.target;
        manual = false;
        target->publish(odometry(Pose(cv::Matx33d::eye(), *local_target),
                                 header(now, "world"), "tinynav_route"));
        announce("navigating");
    }
};

Navigation::Navigation(Config config)
    : rclcpp::Node("tinynav_navigation"), impl_(std::make_unique<Impl>(*this, config)) {}

Navigation::~Navigation() = default;

}  // namespace tinynav::backend
