#include "backend/navigation.hpp"
#include "backend/ros_output.hpp"
#include "maps/navigation_map.hpp"

#include <geometry_msgs/msg/twist.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <thread>

namespace {
using namespace std::chrono_literals;
using namespace tinynav::backend;
using namespace tinynav::maps;
using Bool = std_msgs::msg::Bool;
using String = std_msgs::msg::String;
using Twist = geometry_msgs::msg::Twist;
using CameraInfo = sensor_msgs::msg::CameraInfo;

const cv::Matx33d K(120,0,120, 0,120,90, 0,0,1);
const cv::Matx33d facing_x(0,0,1, -1,0,0, 0,-1,0);

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

struct TempMap {
    char path[64] = "/tmp/tinynav-nav-XXXXXX";

    TempMap() {
        check(mkdtemp(path), "Cannot create temporary directory");
    }

    ~TempMap() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }

    void populate() {
        MapStore db(std::filesystem::path(path) / "map.sqlite3", OpenMode::Create);
        const int shape[] = {70,40,8};
        Fields map;
        map["intrinsics"] = Array::from_mat(cv::Mat(K));
        map["baseline"] = Array::from_mat(cv::Mat(1,1,CV_64F,cv::Scalar(0.1)));
        map["baseline"].shape.clear();
        map["occupancy_grid"] = Array::from_mat(cv::Mat(3,shape,CV_8U,cv::Scalar(1)));
        map["occupancy_meta"] = Array::from_mat(cv::Mat(cv::Vec4f(-2,-2,-0.1,0.1)));
        map["occupancy_meta"].shape = {4};
        map["sdf_map"] = Array::from_mat(cv::Mat(3,shape,CV_32F,cv::Scalar(0)));
        map["vlad_centres"] = Array::from_mat(cv::Mat::ones(2,2,CV_32F));
        db.write(Scope::Map, 0, map);
        Keyframe frame;
        frame.depth_meters = cv::Mat(180,240,CV_32F,cv::Scalar(4));
        frame.features = {1,42,{240,180},K,{{100,50}},cv::Mat::ones(1,2,CV_32F),{1}};
        auto fields = encode_keyframe(frame);
        fields["vlad_descriptor"] = Array::from_mat(cv::Mat::ones(1,4,CV_32F));
        fields["vlad_descriptor"].shape = {4};
        db.write(Scope::Frame, 42, fields);
    }
};

void run() {
    TempMap map;
    map.populate();
    const std::string velocity = "/tinynav_test/velocity";
    {
        auto disabled = std::make_shared<Navigation>(Config{});
        check(disabled->count_publishers(velocity) == 0, "Dry run advertises motion");
    }
    auto nav = std::make_shared<Navigation>(Config{"pi_plus",true});
    auto probe = std::make_shared<rclcpp::Node>("navigation_test");
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(nav);
    exec.add_node(probe);

    const auto latched = rclcpp::QoS(1).transient_local();
    auto path = probe->create_publisher<String>("/tinynav/map_path", latched);
    auto active = probe->create_publisher<Bool>("/nav/active", latched);
    auto paused = probe->create_publisher<Bool>("/nav/paused", latched);
    auto goals = probe->create_publisher<String>("/mapping/cmd_pois", 10);
    auto target = probe->create_publisher<Odom>("/control/target_pose", 10);
    auto info = probe->create_publisher<CameraInfo>("/slam/camera_info", 10);
    auto image = probe->create_publisher<Image>("/slam/depth", 10);
    auto odom = probe->create_publisher<Odom>("/slam/odometry", 10);
    auto visual = probe->create_publisher<Odom>("/slam/odometry_visual", 10);
    auto transform = probe->create_publisher<Odom>("/tinynav/map_from_world", 10);
    auto tracking = probe->create_publisher<Bool>("/tinynav/tracking", 10);

    bool ready{}, loaded{}, done{}, global{}, local{}, progress{};
    int moving{}, stopped{};
    auto state_sub = probe->create_subscription<String>("/tinynav/navigation_status", latched,
        [&](const String& m) {
            ready = m.data.find(R"("ready":true)") != std::string::npos;
            loaded = m.data.find(map.path) != std::string::npos;
        });
    auto cmd_sub = probe->create_subscription<Twist>(velocity, 10, [&](const Twist& m) {
        if (m.linear.x != 0 || m.angular.z != 0) ++moving;
        else ++stopped;
    });
    auto done_sub = probe->create_subscription<Bool>("/mapping/nav_done", 10,
        [&](const Bool& m) { done = m.data; });
    auto global_sub = probe->create_subscription<Path>("/mapping/global_plan", 10,
        [&](const Path& m) { global = m.header.frame_id == "map" && !m.poses.empty(); });
    auto local_sub = probe->create_subscription<Path>("/planning/trajectory_path", 10,
        [&](const Path& m) { local = m.header.frame_id == "world" && !m.poses.empty(); });
    auto progress_sub = probe->create_subscription<String>("/mapping/nav_progress", 10,
        [&](const String& m) { progress = m.data.find("poi_index") != std::string::npos; });

    CameraInfo calibration;
    calibration.width = 240;
    calibration.height = 180;
    std::copy_n(K.val, 9, calibration.k.begin());
    Image pixels;
    pixels.width = 240;
    pixels.height = 180;
    pixels.encoding = "32FC1";
    pixels.step = 240 * sizeof(float);
    cv::Mat depth(180,240,CV_32F,cv::Scalar(4));
    pixels.data.assign(depth.datastart, depth.dataend);

    String directory;
    directory.data = map.path;
    path->publish(directory);
    Bool yes, no;
    yes.data = true;
    bool valid = true, aligned = false, stale = false;
    double x = 0;
    auto tick = [&] {
        Header h;
        h.stamp = probe->now() - rclcpp::Duration::from_seconds(stale ? 15 : 0);
        h.frame_id = "world";
        const auto pose = odometry(Pose(facing_x,{x,0,0.3}), h, "camera");
        calibration.header = pixels.header = h;
        info->publish(calibration);
        tracking->publish(valid ? yes : no);
        odom->publish(pose);
        visual->publish(pose);
        image->publish(pixels);
        transform->publish(odometry(Pose::Identity(), h, aligned ? map.path : "/wrong/map"));
        exec.spin_some();
        std::this_thread::sleep_for(30ms);
    };
    auto wait = [&](auto condition, const char* reason) {
        const auto deadline = std::chrono::steady_clock::now() + 4s;
        while (!condition() && std::chrono::steady_clock::now() < deadline) tick();
        check(condition(), reason);
    };
    auto hold = [&](int frames, const char* reason) {
        const auto before = moving;
        for (int i = 0; i < frames; ++i) tick();
        check(before == moving, reason);
    };
    wait([&] { return loaded && goals->get_subscription_count(); }, "Map load");
    hold(18, "Moved without localization");
    check(!ready, "Accepted transform from previous map");
    aligned = true;
    wait([&] { return ready; }, "Waiting for localization");
    target->publish(odometry(Pose(facing_x,{2,0,0.3}), Header{}, "camera"));
    wait([&] { return local; }, "Manual target preview");
    check(!moving, "Manual preview armed motion");
    String cmd;
    cmd.data = R"({"0":{"position":[2,0,0.3]}})";
    goals->publish(cmd);
    active->publish(yes);
    wait([&] { return moving && local && global && progress; }, "Route did not activate");
    paused->publish(yes);
    stopped = 0;
    wait([&] { return stopped > 1; }, "Pause did not stop");
    hold(5, "Motion while paused");
    paused->publish(no);
    moving = 0;
    wait([&] { return moving; }, "Resume failed");
    valid = false;
    wait([&] { return !ready; }, "Tracking loss");
    hold(5, "Motion after tracking loss");
    valid = true;
    stale = true;
    hold(18, "Motion on stale stamped frames");
    check(!ready, "Stale messages refreshed localization");
    stale = false;
    moving = 0;
    wait([&] { return moving; }, "No recovery after fresh localization");
    x = 2;
    wait([&] { return done; }, "No POI completion");
    hold(6, "Motion after POI completion");
}

}  // namespace

int main() {
    // This test never advertises a hardware command topic.
    setenv("ROS_LOCALHOST_ONLY", "1", 1);
    setenv("ROS_DOMAIN_ID", "191", 1);
    const char* args[] = {"navigation_test","--ros-args","-r","/cmd_vel:=/tinynav_test/velocity"};
    rclcpp::init(4, args);
    int result = 0;
    try { run(); }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        result = 1;
    }
    rclcpp::shutdown();
    return result;
}
