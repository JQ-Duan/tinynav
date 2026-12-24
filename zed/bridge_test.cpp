#include "bridge.hpp"
#include "processing.hpp"
#include "recording.hpp"

#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <cmath>
#include <iostream>
#include <thread>

namespace {
using namespace tinynav::zed;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void test_tracking() {
    Options limits;
    limits.tracking_recovery_frames = 2;
    limits.min_pose_confidence = 5;
    TrackingGuard guard(limits);
    Pose optical = Pose::Identity();
    optical.translation() << 1, 2, 3;
    Pose nav = navigation_pose(optical);
    require(nav.translation().isApprox(Eigen::Vector3d(3,-1,-2)), "world conversion");
    Stamp t = 1000000000;
    auto tick = [&](const Pose& p, int confidence = 100) {
        t += 100000000;
        return guard.update(p, t, confidence);
    };
    require(tick(nav).keyframe, "first pose must be a keyframe");
    require(!tick(nav).keyframe, "stationary frame");
    nav.translation().x() += .04;
    auto moved = tick(nav);
    require(moved.keyframe && std::abs(moved.velocity.x() - .4) < 1e-8, "pose derivative");
    require(tick(nav, 4).rejection == "low_confidence", "confidence gate");
    Pose jump = nav;
    jump.translation().x() += 12;
    jump.rotate(Eigen::AngleAxisd(.1, Eigen::Vector3d::UnitX()));
    require(tick(jump).rejection == "pose_discontinuity" && !tick(jump).accepted, "jump gate");
    auto recovered = tick(jump);
    require(recovered.accepted && recovered.accepted->translation().isApprox(nav.translation()),
            "continuous recovery");
    require(guard.alignment().linear().col(2).isApprox(Eigen::Vector3d::UnitZ()), "preserve gravity");
    Pose tipped = jump;
    tipped.rotate(Eigen::AngleAxisd(1.5, Eigen::Vector3d::UnitX()));
    require(tick(tipped).rejection == "camera_tilt", "reject tilt");
    require(tick(jump).rejection == "tilt_recovery" && !tick(jump).accepted && tick(jump).accepted,
            "tilt recovery must wait for stable frames");
    t += 3000000000;
    require(tick(jump).keyframe, "stationary keyframe timeout");
}

void test_clock() {
    Stamp sdk = 9000000000, ros = 1700000000000000000, mono = 5000000000;
    SensorClock clock([&] { return sdk; }, [&] { return ros; }, [&] { return mono; });
    Sample sample;
    sample.sdk_ns = sdk;
    auto first = clock.image(sdk, sample);
    require(first == ros - 2000000, "sensor margin");
    require(clock.imu(sample).at(0).first == first && clock.imu(sample).empty(), "pair and duplicate");
    sample.sdk_ns -= 1000000000;
    require(clock.imu(sample).empty(), "buffer regression");
    sdk += 30000000;
    ros += 30000000;
    mono += 30000000;
    sample.sdk_ns += 30000000;
    auto second = clock.image(sdk, sample);
    auto after = clock.imu(sample);
    require(after.size() == 2 && after[0].first == first && after[1].first == second &&
            clock.snapshot()["imu_epoch"].asInt() == 1, "rebase pending IMU");
    SensorClock replay(nullptr, nullptr);
    require(replay.image(sdk, sample) == sdk && replay.imu(sample).at(0).first == sample.sdk_ns,
            "preserve SVO timestamps");
}

class FakeCamera final : public Camera {
public:
    explicit FakeCamera(bool fail = false) : fail_(fail) {}
    Information open(const Options& options) override {
        options_ = options;
        Information info;
        info.width = 8;
        info.height = 6;
        info.baseline_m = 0.063;
        info.left = info.right = {100,101,4,3};
        info.imu_hz = 400;
        info.metadata["model"] = "mock";
        return info;
    }
    Stamp now() override { return steady_ns(); }
    std::optional<Sample> poll(bool raw) override {
        Sample sample;
        sample.sdk_ns = now();
        sample.acceleration = {0,0,9.81};
        sample.angular_deg = {0,0,180};
        sample.angular_cov_deg[8] = 2.;
        if (raw) sample.raw = Sample::Raw{{0,1,10},{0,0,90}};
        return sample;
    }
    Result grab(Frame& f, bool confidence) override {
        std::this_thread::sleep_for(5ms);
        if (fail_) throw std::runtime_error("mock capture failed");
        if (!options_.svo.empty() && index_ >= 4) return Result::eof;
        f.sdk_ns = options_.svo.empty() ? now() : 1000000000 + index_ * 33333333;
        f.paired_imu = poll(false);
        f.left = cv::Mat(6, 8, CV_8U, cv::Scalar(5));
        f.right = cv::Mat(6, 8, CV_8U, cv::Scalar(6));
        f.depth = cv::Mat(6, 8, CV_32F, cv::Scalar(2.0));
        if (confidence) f.confidence = cv::Mat(6, 8, CV_32F, cv::Scalar(22));
        if (options_.publish_color) f.bgr = cv::Mat(6, 8, CV_8UC3, cv::Scalar(1,2,3));
        if (!options_.sensor_only) {
            f.image_pose = Pose::Identity();
            f.tracking_state = "OK";
            f.pose_confidence = 98;
        }
        ++index_;
        return Result::frame;
    }
    void start_recording(const std::string& path) override {
        std::ofstream(path, std::ios::binary).put('a');
        recording = true;
    }
    RecordingStatus recording_status() override { return {recording, recording, 0, 0}; }
    void stop_recording() override { recording = false; }
    bool recording = false;
private:
    int index_ = 0;
    bool fail_;
    Options options_;
};

void test_recording(const fs::path& dir) {
    FakeCamera camera;
    Recorder recorder(camera);
    for (const char* filename : {"bad.svo2", "/tmp/bad.svo"}) {
        try {
            recorder.start(filename, 1, {});
            throw std::runtime_error("invalid SVO path accepted");
        } catch (const std::invalid_argument&) {}
    }
    if (fs::space(dir).available < (3ULL<<30)) return;
    auto file = dir / "mock.svo2";
    recorder.start(file.string(), 1, {});
    Stamp now = steady_ns();
    std::ofstream(file, std::ios::app).put('b');
    recorder.tick(true, now);
    require(recorder.state()["recording_progress_verified"].asBool(), "SDK zero-counter progress");
    recorder.tick(false, now + 16000000000LL);
    require(!camera.recording && recorder.state()["stop_reason"] == "sdk_encoder_stalled",
            "stall protection");
    require(fs::exists(dir / "mock.recording.json") && fs::exists(dir / "mock.camera.json"),
            "record metadata");
    bool collision = false;
    try { recorder.start(file.string(), 1, {}); }
    catch (const std::runtime_error&) { collision = true; }
    require(collision && !camera.recording, "refuse overwrite");
}

void test_ros(const fs::path& dir, bool replay) {
    using Image = sensor_msgs::msg::Image;
    using Imu = sensor_msgs::msg::Imu;
    using Info = sensor_msgs::msg::CameraInfo;
    using Trigger = std_srvs::srv::Trigger;
    using Odom = nav_msgs::msg::Odometry;
    using String = std_msgs::msg::String;
    rclcpp::NodeOptions options;
    options.append_parameter_override("publish_color", true);
    options.append_parameter_override("sensor_only", replay);
    options.append_parameter_override("svo", std::string(replay ? "mock.svo2" : ""));
    options.append_parameter_override("raw_evidence_dir", (dir / (replay ? "replay" : "live")).string());
    auto node = std::make_shared<Bridge>(std::make_unique<FakeCamera>(), options);
    auto observer = std::make_shared<rclcpp::Node>("test_sensor");
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    executor.add_node(observer);
    int images = 0;
    bool calibrated = false, uncalibrated = false, info = false, depth = false, color = false;
    bool metadata = false, odometry = false, diagnostics = false;
    auto image_sub = observer->create_subscription<Image>("/camera/camera/infra1/image_rect_raw", 10,
        [&](Image::ConstSharedPtr msg) {
            require(msg->encoding == "mono8" && msg->data.at(0) == 5, "grayscale");
            if (replay) require(rclcpp::Time(msg->header.stamp).nanoseconds() ==
                                1000000000 + images * 33333333, "ordered SVO image");
            ++images;
        });
    auto info_sub = observer->create_subscription<Info>("/camera/camera/infra2/camera_info", 10,
        [&](Info::ConstSharedPtr msg) {
            info = std::abs(msg->p[3] + 6.3) < 1e-8 && msg->width == 8 && msg->d.size() == 5;
        });
    auto depth_sub = observer->create_subscription<Image>("/camera/camera/depth/image_rect_raw", 10,
        [&](Image::ConstSharedPtr msg) { depth = msg->encoding == "32FC1" && msg->step == 32; });
    auto color_sub = observer->create_subscription<Image>("/camera/camera/color/image_raw", 10,
        [&](Image::ConstSharedPtr msg) { color = msg->encoding == "bgr8" && msg->data.at(2) == 3; });
    auto imu_sub = observer->create_subscription<Imu>("/camera/camera/imu", 1000,
        [&](Imu::ConstSharedPtr msg) {
            calibrated = std::abs(msg->angular_velocity.z - radians * 180) < 1e-8 &&
                         std::abs(msg->angular_velocity_covariance[8] - 2*radians*radians) < 1e-10;
        });
    auto raw_sub = observer->create_subscription<Imu>("/camera/camera/imu_raw", 1000,
        [&](Imu::ConstSharedPtr msg) {
            uncalibrated = std::abs(msg->angular_velocity.z - radians * 90) < 1e-8 &&
                           msg->angular_velocity_covariance[8] == 0;
        });
    auto key_sub = observer->create_subscription<Odom>("/slam/keyframe_odom", 10,
        [&](Odom::ConstSharedPtr msg) { odometry = msg->header.frame_id == "world"; });
    auto metadata_sub = observer->create_subscription<String>("/zed/camera_metadata",
        rclcpp::QoS(1).transient_local(), [&](String::ConstSharedPtr msg) {
            metadata = msg->data.find("mock") != std::string::npos;
        });
    auto diag_sub = observer->create_subscription<String>("/zed/capture_diagnostics", 10,
        [&](String::ConstSharedPtr msg) { diagnostics = msg->data.find("frame_imu_timing") != std::string::npos; });
    auto status = observer->create_client<Trigger>("/zed/svo_status");
    require(status->wait_for_service(2s), "SVO service unavailable");
    auto future = status->async_send_request(std::make_shared<Trigger::Request>());
    require(executor.spin_until_future_complete(future, 2s) == rclcpp::FutureReturnCode::SUCCESS &&
            future.get()->success, "SVO status");
    auto deadline = std::chrono::steady_clock::now() + 3s;
    while (std::chrono::steady_clock::now() < deadline &&
           (!image_sub->get_publisher_count() || !metadata || (!replay && !key_sub->get_publisher_count()))) {
        executor.spin_once(10ms);
    }
    node->start();
    deadline = std::chrono::steady_clock::now() + 4s;
    auto complete = [&] {
        return images >= 4 && depth && color && calibrated && info && diagnostics && metadata &&
               (replay ? !node->running() : (odometry && uncalibrated));
    };
    while (!complete() && std::chrono::steady_clock::now() < deadline) executor.spin_once(10ms);
    node->finish();
    executor.spin_some();
    require(complete(), "missing image, calibration, IMU, odometry or diagnostics");
    if (replay) require(images == 4 && !odometry && !uncalibrated, "sensor-only SVO outputs");
    auto evidence = dir / (replay ? "replay" : "live");
    require(fs::file_size(evidence / "sdk.jsonl") > 0 && fs::exists(evidence / "complete.json"),
            "missing SDK evidence");
}

void test_failure() {
    auto node = std::make_shared<Bridge>(std::make_unique<FakeCamera>(true));
    node->start();
    auto deadline = std::chrono::steady_clock::now() + 1s;
    while (node->running() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(5ms);
    bool caught = false;
    try { node->finish(); } catch (const std::runtime_error& e) {
        caught = std::string(e.what()) == "mock capture failed";
    }
    require(caught, "capture worker error lost");
}
}  // namespace

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto dir = fs::temp_directory_path() / ("tinynav-zed-test-" + std::to_string(steady_ns()));
    try {
        require(fs::create_directory(dir), "test directory collision");
        test_tracking();
        test_clock();
        test_recording(dir);
        test_ros(dir, false);
        test_ros(dir, true);
        test_failure();
        fs::remove_all(dir);
        rclcpp::shutdown();
    } catch (const std::exception& e) {
        std::cerr << e.what() << " (test artifacts " << dir << ")\n";
        rclcpp::shutdown();
        return 1;
    }
    return 0;
}
