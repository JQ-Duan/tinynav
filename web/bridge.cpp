#include "web/internal.hpp"

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <boost/beast/core/detail/base64.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace tinynav::web {
namespace {
using Odom = nav_msgs::msg::Odometry;
using Path = nav_msgs::msg::Path;
using Image = sensor_msgs::msg::Image;
using String = std_msgs::msg::String;
using Bool = std_msgs::msg::Bool;
using Float = std_msgs::msg::Float32;
using Twist = geometry_msgs::msg::Twist;
using ClockMs = std::chrono::milliseconds;

template<class M, class T>
void send(const std::shared_ptr<rclcpp::Publisher<M>>& pub, const T& value) {
    M message;
    message.data = value;
    pub->publish(message);
}

Value pose_json(const Odom& msg, bool map) {
    const auto& p = msg.pose.pose.position;
    const auto& q = msg.pose.pose.orientation;
    auto pose = point(p.x, p.y);
    pose["z"] = p.z;
    pose["qx"] = q.x; pose["qy"] = q.y; pose["qz"] = q.z; pose["qw"] = q.w;
    const double fx = 2 * (q.x*q.z + q.w*q.y), fy = 2 * (q.y*q.z - q.w*q.x);
    pose["yaw"] = std::hypot(fx,fy) > 1e-9 ? std::atan2(fy,fx) : 0.;
    pose["timestamp"] = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9;
    pose["source"] = map ? "map" : "slam";
    return pose;
}

std::string png64(const cv::Mat& image) {
    std::vector<unsigned char> data;
    if (!cv::imencode(".png", image, data)) return {};
    namespace b64 = boost::beast::detail::base64;
    std::string out(b64::encoded_size(data.size()), '\0');
    out.resize(b64::encode(out.data(), data.data(), data.size()));
    return out;
}

cv::Mat pixels(const Image& msg) {
    const auto& e = msg.encoding;
    int type;
    if (e == "rgb8" || e == "bgr8") type = CV_8UC3;
    else if (e == "rgba8" || e == "bgra8") type = CV_8UC4;
    else if (e == "mono8" || e == "8UC1") type = CV_8U;
    else if (e == "32FC1" && !msg.is_bigendian) type = CV_32F;
    else if (e == "16UC1" && !msg.is_bigendian) type = CV_16U;
    else return {};
    if (!msg.width || !msg.height || msg.width > 16384 || msg.height > 16384 ||
        msg.step < msg.width * CV_ELEM_SIZE(type) || msg.data.size() < size_t(msg.step)*msg.height)
        return {};
    cv::Mat raw(msg.height, msg.width, type, const_cast<unsigned char*>(msg.data.data()), msg.step);
    cv::Mat out;
    if (type == CV_32F || type == CV_16U) {
        cv::Mat depth;
        raw.convertTo(depth, CV_32F);
        std::vector<float> valid;
        for (auto& pixel : cv::Mat_<float>(depth)) {
            if (std::isfinite(pixel) && pixel > 0) valid.push_back(pixel);
            else pixel = 0;
        }
        float limit = 1.f;
        if (!valid.empty()) {
            auto p = valid.begin() + ((valid.size() - 1) * 95 / 100);
            std::nth_element(valid.begin(), p, valid.end());
            limit = *p;
        }
        depth.convertTo(out, CV_8U, 255. / (limit + 1e-6));
        cv::applyColorMap(out, out, cv::COLORMAP_JET);
    } else if (e == "rgb8") cv::cvtColor(raw, out, cv::COLOR_RGB2BGR);
    else if (e == "rgba8") cv::cvtColor(raw, out, cv::COLOR_RGBA2BGR);
    else if (e == "bgra8") cv::cvtColor(raw, out, cv::COLOR_BGRA2BGR);
    else out = raw;  // Consumed while the input ROS message is still alive.
    return out;
}

std::string height_image(const Image& image) {
    auto bgr = pixels(image);
    if (bgr.empty()) return {};
    cv::Mat field(bgr.size(), CV_8U, cv::Scalar(0));
    auto key = [](const cv::Vec3b& p) { return (p[0]<<16) | (p[1]<<8) | p[2]; };
    if (bgr.channels() == 3) {
        static const auto lut = [key] {
            cv::Mat ramp(256, 1, CV_8U), colors;
            for (int i = 0; i < 256; ++i) ramp.at<uchar>(i) = static_cast<uchar>(i);
            cv::applyColorMap(ramp, colors, cv::COLORMAP_JET);
            std::unordered_map<int, uchar> table;
            for (int i = 0; i < 256; ++i) table[key(colors.at<cv::Vec3b>(i))] = static_cast<uchar>(i);
            return table;
        }();
        for (int y = 0; y < bgr.rows; ++y)
            for (int x = 0; x < bgr.cols; ++x) {
                auto it = lut.find(key(bgr.at<cv::Vec3b>(y, x)));
                if (it != lut.end()) field.at<uchar>(y, x) = it->second;
            }
    } else field = bgr;
    cv::Mat flipped;
    cv::flip(field.t(), flipped, 0);
    return png64(flipped);
}

Value voxels(const sensor_msgs::msg::PointCloud2& msg) {
    Value out(Json::arrayValue);
    if (!msg.width || !msg.height || msg.point_step < 12 || msg.is_bigendian ||
        msg.row_step < size_t(msg.width)*msg.point_step ||
        msg.data.size() < size_t(msg.height)*msg.row_step) return out;
    std::map<std::string, unsigned> offsets;
    for (auto& f : msg.fields)
        if (f.datatype == sensor_msgs::msg::PointField::FLOAT32 && f.offset <= msg.point_step - 4)
            offsets[f.name] = f.offset;
    if (!offsets.count("x") || !offsets.count("y") || !offsets.count("z")) return out;
    auto count = size_t(msg.width) * msg.height;
    for (std::size_t i = 0; i < count; i += (count + 2499) / 2500) {
        auto p = msg.data.data() + (i / msg.width) * msg.row_step + (i % msg.width) * msg.point_step;
        auto field = [&](const char* name) {
            float v;
            std::memcpy(&v, p + offsets.at(name), sizeof(v));
            return v;
        };
        auto x = field("x"), y = field("y"), z = field("z");
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        Value pt = point(x,y);
        pt["z"] = z;
        out.append(pt);
    }
    return out;
}
}  // namespace

std::vector<std::string> topics(const std::string& mode) {
    return {mode == "looper" ? "/camera/camera/color/image_rect_raw/compressed"
                             : "/camera/camera/color/image_raw",
            "/camera/camera/infra1/image_rect_raw", "/camera/camera/infra2/image_rect_raw",
            "/slam/depth"};
}

Telemetry::Telemetry() {
    for (auto field : {"trajectory","footprint","voxel_points"}) planning[field] = Value(Json::arrayValue);
    for (auto field : {"esdf_image","obstacle_image","grid_info","odom_pose"}) planning[field] = Value();
    reset_map();
}
void Telemetry::reset_map() {
    planning["localized"] = false;
    for (auto field : {"map_pose","nav_target_pose","odom_pose_at_kf"}) planning[field] = Value();
    for (auto field : {"global_path","map_global_path"}) planning[field] = Value(Json::arrayValue);
    nav = progress = Value();
}

struct Bridge::Impl {
    Telemetry& state;
    rclcpp::Node node{"tinynav_web", rclcpp::NodeOptions().use_global_arguments(false)};
    rclcpp::executors::SingleThreadedExecutor executor;
    std::atomic<bool> stop{false};
    std::thread spin;
    std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions;
    rclcpp::TimerBase::SharedPtr watchdog;
    std::mutex cmd_lock, preview_lock;
    std::map<std::pair<std::string,bool>, std::weak_ptr<Preview>> previews;
    Clock::time_point stop_at{};
    rclcpp::QoS sticky{rclcpp::QoS(1).transient_local()};
    rclcpp::Publisher<Bool>::SharedPtr active = node.create_publisher<Bool>("/nav/active", sticky);
    rclcpp::Publisher<Bool>::SharedPtr paused = node.create_publisher<Bool>("/nav/paused", sticky);
    rclcpp::Publisher<String>::SharedPtr map = node.create_publisher<String>("/tinynav/map_path", sticky);
    rclcpp::Publisher<String>::SharedPtr goals = node.create_publisher<String>("/mapping/cmd_pois", 10);
    rclcpp::Publisher<String>::SharedPtr service = node.create_publisher<String>("/service/state", 10);
    rclcpp::Publisher<String>::SharedPtr action = node.create_publisher<String>("/service/command", 10);
    rclcpp::Publisher<Twist>::SharedPtr velocity = node.create_publisher<Twist>("/cmd_vel", 10);
    rclcpp::Publisher<Odom>::SharedPtr manual = node.create_publisher<Odom>("/control/target_pose", 10);
    std::string expected_map;
    cv::Matx23d transform{1.,0.,0.,0.,1.,0.};

    template<typename Msg, typename Func>
    void watch(const std::string& topic, Func callback, rclcpp::QoS qos = rclcpp::QoS(5).best_effort()) {
        subscriptions.push_back(node.create_subscription<Msg>(topic, qos,
            [this, callback](typename Msg::ConstSharedPtr m) {
                try {callback(*m);}
                catch (const std::exception& e) {
                    RCLCPP_WARN_THROTTLE(node.get_logger(), *node.get_clock(), 5000, "%s", e.what());
                }
            }));
    }
    void global() {
        auto& global = state.planning["global_path"];
        global = Value(Json::arrayValue);
        for (const auto& pose : state.planning["map_global_path"]) {
            auto p = transform * cv::Vec3d(pose["x"].asDouble(), pose["y"].asDouble(), 1.);
            global.append(point(p[0], p[1]));
        }
    }
    explicit Impl(Telemetry& data) : state(data) {
        watch<String>("/service/command", [this](const auto& msg) {
            // This topic also carries robot actions. Only accept the manager's
            // three lifecycle commands. The HTTP dispatcher owns all state.
            auto cmd = msg.data;
            const auto start = cmd.find_first_not_of(" \t\n\r");
            if (start == std::string::npos) return;
            cmd = cmd.substr(start, cmd.find_last_not_of(" \t\n\r") - start + 1);
            if (cmd != "realsense_bag_record" && cmd != "rosbag_build_map" && cmd != "navigation")
                return;
            std::lock_guard guard(state.lock);
            if (state.commands.size() < 10) state.commands.push_back(std::move(cmd));
        }, rclcpp::QoS(10));
        watch<Float>("/mapping/percent", [this](const auto& msg) {
            if (!std::isfinite(msg.data)) return;
            std::lock_guard guard(state.lock);
            state.percent = std::clamp(msg.data, 0.f, 100.f);
        });
        watch<Float>("/battery", [this](const auto& msg) {
            std::lock_guard guard(state.lock);
            state.battery = msg.data;
        }, sticky);
        watch<Bool>("/mapping/nav_done", [this](const auto& msg) {
            if (!msg.data) return;
            send(active, false);
            std::lock_guard guard(state.lock);
            ++state.completed;
        }, rclcpp::QoS(10));
        watch<String>("/mapping/nav_progress", [this](const auto& msg) {
            auto progress = parse(msg.data);
            std::lock_guard guard(state.lock);
            state.progress = std::move(progress);
        });
        watch<String>("/tinynav/navigation_status", [this](const auto& msg) {
            auto nav = parse(msg.data);
            std::lock_guard guard(state.lock);
            if (expected_map.empty() || nav["map_path"].asString() != expected_map) return;
            state.planning["localized"] = nav["ready"].asBool();
            state.nav = std::move(nav);
        }, sticky);
        for (const std::string topic : {"/slam/odometry_visual", "/mapping/current_pose_in_map",
                                        "/map/relocalization", "/control/target_pose"}) {
            watch<Odom>(topic, [this,topic](const auto& msg) {
                std::lock_guard guard(state.lock);
                if (topic == "/control/target_pose") {
                    const auto& p = msg.pose.pose.position;
                    state.planning["nav_target_pose"] = point(p.x, p.y);
                } else if (topic == "/slam/odometry_visual") {
                    state.pose = state.planning["odom_pose"] = pose_json(msg, false);
                    state.last_pose = Clock::now();
                } else if (!expected_map.empty()) {
                    state.pose = state.planning["map_pose"] = pose_json(msg, true);
                    state.planning["odom_pose_at_kf"] = state.planning["odom_pose"];
                }
            });
        }
        watch<Image>("/planning/height_map", [this](const auto& msg) {
            auto image = height_image(msg);
            std::lock_guard guard(state.lock);
            state.planning["esdf_image"] = image;
            state.last_plan = Clock::now();
        });
        watch<nav_msgs::msg::OccupancyGrid>("/planning/obstacle_mask", [this](const auto& msg) {
            const auto& g = msg.info;
            if (!g.width || !g.height || size_t(g.width)*g.height != msg.data.size()) return;
            cv::Mat view(g.height, g.width, CV_8S, const_cast<signed char*>(msg.data.data()));
            cv::Mat flipped;
            cv::flip(view > 50, flipped, 0);
            auto image = png64(flipped);
            Value info;
            info["origin_x"] = g.origin.position.x; info["origin_y"] = g.origin.position.y;
            info["width"] = g.width; info["height"] = g.height; info["resolution"] = g.resolution;
            std::lock_guard guard(state.lock);
            state.planning["grid_info"] = info;
            state.planning["obstacle_image"] = image;
            state.last_plan = Clock::now();
        });
        for (bool global_path : {false, true}) {
            watch<Path>(global_path ? "/mapping/global_plan" : "/planning/trajectory_path",
                [this,global_path](const auto& msg) {
                    Value points(Json::arrayValue);
                    for (auto& p : msg.poses) points.append(point(p.pose.position.x, p.pose.position.y));
                    std::lock_guard guard(state.lock);
                    state.planning[global_path ? "map_global_path" : "trajectory"] = std::move(points);
                    if (global_path) global();
                });
        }
        watch<tf2_msgs::msg::TFMessage>("/tf", [this](const auto& msg) {
            for (auto& t : msg.transforms) {
                if (t.header.frame_id != "world" || t.child_frame_id != "map") continue;
                auto& q = t.transform.rotation;
                auto& p = t.transform.translation;
                std::lock_guard guard(state.lock);
                transform = {1 - 2*(q.y*q.y + q.z*q.z), 2*(q.x*q.y - q.z*q.w), p.x,
                             2*(q.x*q.y + q.z*q.w), 1 - 2*(q.x*q.x + q.z*q.z), p.y};
                global();
            }
        });
        watch<sensor_msgs::msg::PointCloud>("/planning/footprint", [this](const auto& msg) {
            Value edge(Json::arrayValue);
            const auto n = msg.points.size();
            for (std::size_t i = 0; i < n; i += (n >= 84 && n % 21 == 0) ? 21 : 1)
                edge.append(point(msg.points[i].x, msg.points[i].y));
            std::lock_guard guard(state.lock);
            state.planning["footprint"] = std::move(edge);
        });
        watch<sensor_msgs::msg::PointCloud2>("/planning/occupied_voxels", [this](const auto& msg) {
            auto pts = voxels(msg);
            std::lock_guard guard(state.lock);
            state.planning["voxel_points"] = std::move(pts);
        });
        watchdog = node.create_wall_timer(ClockMs(50), [this] {
            std::lock_guard guard(cmd_lock);
            if (stop_at != Clock::time_point{} && Clock::now() >= stop_at) {
                velocity->publish(Twist());
                stop_at = {};
            }
        });
        executor.add_node(node.get_node_base_interface());
        spin = std::thread([this] {
            try {
                while (!stop && rclcpp::ok()) executor.spin_once(ClockMs(20));
            } catch (const std::exception& e) { RCLCPP_ERROR(node.get_logger(), "%s", e.what()); }
        });
    }
    ~Impl() {
        stop = true;
        if (spin.joinable()) spin.join();
    }
};
Bridge::Bridge(Telemetry& state) : impl_(std::make_unique<Impl>(state)) {}
Bridge::~Bridge() = default;

void Bridge::map(const fs::path& dir) {
    std::lock_guard guard(impl_->state.lock);
    impl_->expected_map = dir.string();
    impl_->transform = {1.,0.,0.,0.,1.,0.};
    send(impl_->map, dir.string());
}
void Bridge::publish_state(const std::string& state) { send(impl_->service, state); }
void Bridge::goals(const Value& pois) { send(impl_->goals, encode(pois)); }
void Bridge::active(bool value) { send(impl_->active, value); }
void Bridge::paused(bool value) { send(impl_->paused, value); }
void Bridge::action(const std::string& cmd) { send(impl_->action, "play " + cmd); }

void Bridge::manual(double x, double y, double z) {
    Odom msg;
    msg.header.frame_id = "odom";
    msg.header.stamp = impl_->node.now();
    msg.child_frame_id = "camera";
    auto& p = msg.pose.pose.position;
    p.x = x; p.y = y; p.z = z;
    msg.pose.pose.orientation.w = 1.;
    impl_->manual->publish(msg);
}

void Bridge::velocity(double x, double y, double z) {
    Twist msg;
    msg.linear.x = x; msg.linear.y = y; msg.angular.z = z;
    std::lock_guard guard(impl_->cmd_lock);
    impl_->velocity->publish(msg);
    impl_->stop_at = x || y || z ? Clock::now() + ClockMs(400) : Clock::time_point{};
}

std::shared_ptr<Preview> Bridge::preview(const std::string& topic, bool high) {
    std::lock_guard guard(impl_->preview_lock);
    auto& handle = impl_->previews[{topic, high}];
    if (auto cached = handle.lock()) return cached;
    auto out = std::make_shared<Preview>();
    handle = out;
    auto publish = [handle, high, last = std::make_shared<Clock::time_point>()](auto decode) {
        if (Clock::now() - *last < ClockMs(50)) return;
        *last = Clock::now();
        auto stream = handle.lock();
        if (!stream) return;
        try {
            auto image = decode();
            if (image.empty()) return;
            double scale = double(high ? 640 : 320) / std::max(image.cols, image.rows);
            if (scale < 1.) cv::resize(image, image, {}, scale, scale, cv::INTER_AREA);
            std::vector<uchar> jpg;
            if (!cv::imencode(".jpg", image, jpg, {cv::IMWRITE_JPEG_QUALITY, high ? 80 : 50})) return;
            std::lock_guard lock(stream->lock);
            stream->jpeg.assign(jpg.begin(), jpg.end());
        } catch (const cv::Exception&) {}
    };
    if (topic.find("/compressed") != std::string::npos) {
        using Compressed = sensor_msgs::msg::CompressedImage;
        out->subscription = impl_->node.create_subscription<Compressed>(topic, rclcpp::SensorDataQoS(),
            [publish](Compressed::ConstSharedPtr msg) {
                publish([&] { return cv::imdecode(msg->data, cv::IMREAD_COLOR); });
            });
    } else {
        out->subscription = impl_->node.create_subscription<Image>(topic, rclcpp::SensorDataQoS(),
            [publish](Image::ConstSharedPtr msg) { publish([&] { return pixels(*msg); }); });
    }
    return out;
}
}  // namespace tinynav::web
