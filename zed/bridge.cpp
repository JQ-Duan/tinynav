#include "bridge.hpp"
#include "processing.hpp"
#include "recording.hpp"

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace tinynav::zed {
namespace {

using Info = sensor_msgs::msg::CameraInfo;
using Image = sensor_msgs::msg::Image;
using Imu = sensor_msgs::msg::Imu;
using Odom = nav_msgs::msg::Odometry;
using PoseStamped = geometry_msgs::msg::PoseStamped;
using TF = tf2_msgs::msg::TFMessage;
using String = std_msgs::msg::String;
using Trigger = std_srvs::srv::Trigger;
template<class T> using Publisher = typename rclcpp::Publisher<T>::SharedPtr;

String message(const Json::Value& data) {
    String msg;
    msg.data = json(data);
    return msg;
}

Json::Value vector_json(const Triple& v, double scale = 1.) {
    Json::Value result;
    for (auto x : v) result.append(x * scale);
    return result;
}

Image image(const cv::Mat& data, const char* encoding, Stamp stamp, const char* frame) {
    Image msg;
    msg.header.frame_id = frame;
    msg.header.stamp = rclcpp::Time(stamp);
    msg.width = data.cols;
    msg.height = data.rows;
    msg.encoding = encoding;
    msg.step = data.cols * data.elemSize();
    msg.data.resize(std::size_t(msg.step) * data.rows);
    for (int r = 0; r < data.rows; ++r) {
        std::memcpy(msg.data.data() + std::size_t(r) * msg.step, data.ptr(r), msg.step);
    }
    return msg;
}

Info camera_info(const Information& info, const Lens& lens, const Image& source, double baseline = 0) {
    Info msg;
    msg.header = source.header;
    msg.width = info.width;
    msg.height = info.height;
    msg.distortion_model = "plumb_bob";
    msg.d.resize(5);
    msg.k = {lens.fx,0,lens.cx, 0,lens.fy,lens.cy, 0,0,1};
    msg.r = {1,0,0, 0,1,0, 0,0,1};
    msg.p = {lens.fx,0,lens.cx,-lens.fx*baseline, 0,lens.fy,lens.cy,0, 0,0,1,0};
    return msg;
}

Imu imu_message(Stamp stamp, const Sample& sample, bool raw) {
    Imu msg;
    msg.header.frame_id = "camera_imu";
    msg.header.stamp = rclcpp::Time(stamp);
    msg.orientation_covariance[0] = -1.;
    auto a = raw ? sample.raw->acceleration : sample.acceleration;
    auto w = raw ? sample.raw->angular_deg : sample.angular_deg;
    msg.linear_acceleration.x = a[0];
    msg.linear_acceleration.y = a[1];
    msg.linear_acceleration.z = a[2];
    msg.angular_velocity.x = w[0] * radians;
    msg.angular_velocity.y = w[1] * radians;
    msg.angular_velocity.z = w[2] * radians;
    if (!raw) {
        msg.linear_acceleration_covariance = sample.accel_cov;
        for (int i = 0; i < 9; ++i) {
            msg.angular_velocity_covariance[i] = sample.angular_cov_deg[i] * radians * radians;
        }
    }
    return msg;
}

Odom odometry(const Pose& pose, Stamp stamp) {
    Odom msg;
    msg.header.frame_id = "world";
    msg.child_frame_id = "camera";
    msg.header.stamp = rclcpp::Time(stamp);
    auto& p = msg.pose.pose;
    p.position.x = pose.translation().x();
    p.position.y = pose.translation().y();
    p.position.z = pose.translation().z();
    Eigen::Quaterniond q(pose.linear());
    q.normalize();
    p.orientation.x = q.x();
    p.orientation.y = q.y();
    p.orientation.z = q.z();
    p.orientation.w = q.w();
    return msg;
}

void fixed_transform(TF& msg, const char* parent, const char* child, double x = 0) {
    geometry_msgs::msg::TransformStamped t;
    t.header.frame_id = parent;
    t.child_frame_id = child;
    t.transform.rotation.w = 1.;
    t.transform.translation.x = x;
    msg.transforms.push_back(t);
}

class CaptureTiming {
public:
    void add(const Json::Value& stats, bool success, Stamp stamp) {
        auto increment = [&](const char* name, bool count) {
            window_[name] = window_[name].asUInt() + unsigned(count);
        };
        increment("attempts", true);
        increment("successful_frames", success);
        increment("grab_failures", !success);
        double gap = success ? stats["last_image_gap_s"].asDouble() : 0;
        window_["max_image_gap_s"] = std::max(window_["max_image_gap_s"].asDouble(), gap);
        Json::Value row;
        row["timestamp_ns"] = Json::Int64(stamp);
        row["success"] = success;
        row["image_gap_s"] = gap;
        row["sdk_dropped_frames"] = stats["sdk_dropped_frames"];
        row["grab_status"] = stats["grab_status"];
        for (const auto* name : {"grab_s", "retrieve_s", "recording_s", "depth_s", "left_s",
                                 "right_s", "color_s", "confidence_s", "position_s", "lock_wait_s",
                                 "loop_idle_s", "frame_total_s"}) {
            auto stage = stats[name].asDouble();
            row["stages"][name] = stage;
            auto& largest = window_["stage_max_s"][name];
            auto& sum = window_["stage_sum_s"][name];
            largest = std::max(largest.asDouble(), stage);
            sum = sum.asDouble() + stage;
        }
        if (!success || gap > threshold || stats["frame_total_s"].asDouble() > threshold ||
            stats["loop_idle_s"].asDouble() > threshold) {
            Json::Value event;
            event["sequence"] = Json::UInt64(++count_);
            event["current"] = row;
            event["previous"] = previous_;
            recent_.push_back(std::move(event));
            if (recent_.size() > 16) recent_.pop_front();
        }
        previous_ = std::move(row);
    }
    Json::Value snapshot() {
        Json::Value data;
        data["window"] = std::move(window_);
        window_ = Json::Value();
        data["threshold_s"] = threshold;
        data["event_count"] = Json::UInt64(count_);
        auto& events = data["recent_events"] = Json::Value(Json::arrayValue);
        for (const auto& event : recent_) events.append(event);
        return data;
    }
private:
    static constexpr double threshold = .1;
    Json::Value window_, previous_;
    std::deque<Json::Value> recent_;
    std::uint64_t count_ = 0;
};

Options read_options(rclcpp::Node& node, Json::Value& args) {
    Options o;
    if (auto* dir = std::getenv("TINYNAV_RAW_EVIDENCE_DIR")) o.raw_evidence_dir = dir;
    auto read = [&](const char* name, auto& field) {
        rcl_interfaces::msg::ParameterDescriptor descriptor;
        descriptor.read_only = true;
        field = node.declare_parameter(name, field, descriptor);
        args[name] = field;
    };
    read("resolution", o.resolution);
    read("fps", o.fps);
    read("depth_mode", o.depth_mode);
    read("tracking_mode", o.tracking_mode);
    read("sensor_only", o.sensor_only);
    read("publish_color", o.publish_color);
    read("output_width", o.output_width);
    read("output_height", o.output_height);
    read("min_depth", o.min_depth);
    read("max_depth", o.max_depth);
    read("svo", o.svo);
    read("raw_evidence_dir", o.raw_evidence_dir);
    read("keyframe_translation", o.keyframe_translation);
    read("keyframe_rotation_deg", o.keyframe_rotation_deg);
    read("min_pose_confidence", o.min_pose_confidence);
    read("max_tracking_step", o.max_tracking_step);
    read("max_tracking_speed", o.max_tracking_speed);
    read("max_tracking_angular_speed", o.max_tracking_angular_speed);
    read("tracking_recovery_frames", o.tracking_recovery_frames);
    read("max_camera_tilt_deg", o.max_camera_tilt_deg);
    o.validate();
    node.declare_parameter("svo_output_path", std::string());
    node.declare_parameter("svo_min_free_gib", 6.0);
    return o;
}

}  // namespace

struct Bridge::Impl {
    Bridge& node;
    std::unique_ptr<Camera> camera;
    Json::Value args;
    Options options;
    Information info;
    SensorClock clock;
    TrackingGuard guard;
    Recorder recorder;
    std::unique_ptr<Evidence> evidence;

    Publisher<Image> left, right, color, depth, confidence, slam_depth, key_image, key_depth;
    Publisher<Info> left_info, right_info, color_info, slam_info;
    Publisher<Imu> imu, raw_imu;
    Publisher<PoseStamped> vio_image, vio_fast;
    Publisher<Odom> odom, raw_odom, visual_odom, key_odom;
    Publisher<String> metadata, diagnostics, tracking;
    Publisher<TF> tf, tf_static;
    std::vector<rclcpp::Service<Trigger>::SharedPtr> services;

    std::atomic<bool> stopped{false};
    std::mutex recording_mutex, queue_mutex, stats_mutex;
    std::condition_variable queue_changed;
    std::optional<Frame> pending;
    std::exception_ptr error;
    std::thread capture_thread, imu_thread, publisher_thread;
    double poll_hz;
    Stamp last_tracking_diag = 0;
    Json::Value imu_stats, publication, latest_imu;
    std::uint64_t submitted = 0, dropped = 0, published = 0;

    Impl(Bridge& n, std::unique_ptr<Camera> source)
        : node(n), camera(std::move(source)), options(read_options(n, args)),
          info(camera->open(options)),
          clock(options.svo.empty() ? SensorClock::Clock([this] { return camera->now(); }) : nullptr,
                [this] { return node.now().nanoseconds(); }),
          guard(options), recorder(*camera), poll_hz(std::max(500., info.imu_hz * 2)) {
        if (info.width < 1 || info.height < 1 || !(info.baseline_m > 0) ||
            !(info.left.fx > 0 && info.left.fy > 0 && info.right.fx > 0 && info.right.fy > 0)) {
            throw std::runtime_error("invalid ZED calibration");
        }
        imu_stats["native_sampling_hz"] = info.imu_hz;
        imu_stats["target_poll_hz"] = poll_hz;
        auto& data = info.metadata;
        data["bridge_arguments"] = args;
        data["imu_polling"] = imu_stats;
        data["ros_timestamp_clock"] = options.svo.empty() ? "sdk_current_to_ros_shared_offset" : "recorded_sdk";
        data["publication_pipeline"]["threaded"] = true;
        data["publication_pipeline"]["pending_frames"] = 1;
        if (!options.raw_evidence_dir.empty()) {
            evidence = std::make_unique<Evidence>(options.raw_evidence_dir, data);
        }
        left = n.create_publisher<Image>("/camera/camera/infra1/image_rect_raw", 10);
        right = n.create_publisher<Image>("/camera/camera/infra2/image_rect_raw", 10);
        color = n.create_publisher<Image>("/camera/camera/color/image_raw", 10);
        depth = n.create_publisher<Image>("/camera/camera/depth/image_rect_raw", 10);
        left_info = n.create_publisher<Info>("/camera/camera/infra1/camera_info", 10);
        right_info = n.create_publisher<Info>("/camera/camera/infra2/camera_info", 10);
        color_info = n.create_publisher<Info>("/camera/camera/color/camera_info", 10);
        imu = n.create_publisher<Imu>("/camera/camera/imu", 1000);
        raw_imu = n.create_publisher<Imu>("/camera/camera/imu_raw", 1000);
        diagnostics = n.create_publisher<String>("/zed/capture_diagnostics", 10);
        auto latched = rclcpp::QoS(1).reliable().transient_local();
        metadata = n.create_publisher<String>("/zed/camera_metadata", latched);
        metadata->publish(message(data));
        tf_static = n.create_publisher<TF>("/tf_static", latched);
        TF transforms;
        fixed_transform(transforms, "camera_left_optical_frame", "camera_color_optical_frame");
        fixed_transform(transforms, "camera", "camera_left_optical_frame");
        fixed_transform(transforms, "camera", "camera_depth_optical_frame");
        fixed_transform(transforms, "camera", "camera_right_optical_frame", info.baseline_m);
        tf_static->publish(transforms);
        if (!options.sensor_only) {
            tf = n.create_publisher<TF>("/tf", 100);
            slam_info = n.create_publisher<Info>("/slam/camera_info", 10);
            vio_image = n.create_publisher<PoseStamped>("/camera/camera/vio_image", 10);
            vio_fast = n.create_publisher<PoseStamped>("/camera/camera/vio_100hz", 10);
            odom = n.create_publisher<Odom>("/slam/odometry", 10);
            raw_odom = n.create_publisher<Odom>("/slam/odometry_raw", 10);
            visual_odom = n.create_publisher<Odom>("/slam/odometry_visual", 10);
            key_odom = n.create_publisher<Odom>("/slam/keyframe_odom", 10);
            key_image = n.create_publisher<Image>("/slam/keyframe_image", 10);
            key_depth = n.create_publisher<Image>("/slam/keyframe_depth", 10);
            confidence = n.create_publisher<Image>("/slam/depth_confidence", 10);
            slam_depth = n.create_publisher<Image>("/slam/depth", 10);
            tracking = n.create_publisher<String>("/slam/tracking_diagnostics", 10);
        }
        for (std::string action : {"start_svo", "stop_svo", "svo_status"}) {
            services.push_back(n.create_service<Trigger>("/zed/" + action,
                [this, action](std::shared_ptr<Trigger::Request>, std::shared_ptr<Trigger::Response> response) {
                    std::lock_guard<std::mutex> lock(recording_mutex);
                    try {
                        if (action == "start_svo") {
                            if (!options.svo.empty()) throw std::runtime_error("cannot record an SVO during replay");
                            recorder.start(node.get_parameter("svo_output_path").as_string(),
                                           node.get_parameter("svo_min_free_gib").as_double(), info.metadata);
                        } else if (action == "stop_svo") recorder.stop("requested");
                        response->message = json(recorder.state());
                        response->success = true;
                    } catch (const std::exception& e) {
                        response->message = e.what();
                        response->success = false;
                    }
                }));
        }
    }

    void poll() {
        const auto interval = std::chrono::nanoseconds(static_cast<Stamp>(1e9 / poll_hz));
        Stamp last = 0, previous = steady_ns();
        double max_poll = 0, max_gap = 0;
        std::uint64_t count = 0;
        while (!stopped) {
            auto started = std::chrono::steady_clock::now();
            const Stamp current = steady_ns();
            max_poll = std::max(max_poll, (current - previous) * 1e-9);
            previous = current;
            auto sample = camera->poll(options.svo.empty() && raw_imu->get_subscription_count());
            if (sample) {
                for (auto& [stamp, item] : clock.imu(*sample)) {
                    if (evidence) {
                        Json::Value row;
                        row["timestamp_ns"] = Json::Int64(stamp);
                        row["acceleration_m_s2"] = vector_json(item.acceleration);
                        row["angular_velocity_rad_s"] = vector_json(item.angular_deg, radians);
                        evidence->submit("imu", std::move(row));
                    }
                    imu->publish(imu_message(stamp, item, false));
                    if (item.raw) raw_imu->publish(imu_message(stamp, item, true));
                    if (last) max_gap = std::max(max_gap, (stamp - last) * 1e-9);
                    last = stamp;
                    std::lock_guard<std::mutex> lock(stats_mutex);
                    imu_stats["samples"] = Json::UInt64(++count);
                    imu_stats["max_header_gap_s"] = max_gap;
                    imu_stats["max_poll_interval_s"] = max_poll;
                    latest_imu["sdk_ns"] = Json::Int64(item.sdk_ns);
                    latest_imu["ros_ns"] = Json::Int64(stamp);
                    latest_imu["read_monotonic_ns"] = Json::Int64(current);
                }
            }
            std::this_thread::sleep_until(started + interval);
        }
    }

    void capture();
    void publish();
    void publish_frame(const Frame& frame);
    void publish_tracking(const Frame& frame, const Image& left_msg, const Image& depth_msg);
    void run(void (Impl::*task)()) {
        try {
            (this->*task)();
        } catch (...) {
            std::lock_guard<std::mutex> lock(queue_mutex);
            if (!error) error = std::current_exception();
        }
        stop();
    }
    void stop() {
        std::lock_guard<std::mutex> lock(queue_mutex);
        stopped = true;
        queue_changed.notify_all();
    }

    void join() {
        stop();
        for (auto* worker : {&capture_thread, &imu_thread, &publisher_thread}) {
            if (worker->joinable()) worker->join();
        }
        std::lock_guard<std::mutex> lock(recording_mutex);
        recorder.stop("camera_shutdown");
        evidence.reset();
    }
};

void Bridge::Impl::capture() {
    Stamp last = 0, last_diag = 0, finished = steady_ns();
    CaptureTiming timing;
    double max_gap = 0;
    std::uint64_t count = 0;
    Json::Value pairs(Json::arrayValue);
    while (!stopped) {
        Stamp started = steady_ns();
        Frame f;
        f.stats["loop_idle_s"] = (started - finished) * 1e-9;
        Result result;
        {
            std::lock_guard<std::mutex> lock(recording_mutex);
            f.stats["lock_wait_s"] = (steady_ns() - started) * 1e-9;
            result = camera->grab(f, confidence && (evidence || confidence->get_subscription_count()));
            Stamp before = steady_ns();
            recorder.tick(result == Result::frame, before);
            f.stats["recording_s"] = (steady_ns() - before) * 1e-9;
        }
        if (result == Result::eof) break;
        if (result == Result::frame) {
            const cv::Size size(info.width, info.height);
            if (f.left.size() != size || f.right.size() != size || f.depth.size() != size ||
                f.left.type() != CV_8UC1 || f.right.type() != CV_8UC1 || f.depth.type() != CV_32FC1 ||
                (options.publish_color && (f.bgr.size() != size || f.bgr.type() != CV_8UC3)) ||
                (!f.confidence.empty() && (f.confidence.size() != size || f.confidence.type() != CV_32FC1))) {
                throw std::runtime_error("invalid frame dimensions or encoding from ZED");
            }
            auto stamp = f.stamp_ns = clock.image(f.sdk_ns, f.paired_imu);
            double gap = last ? (stamp - last) * 1e-9 : 0;
            last = stamp;
            max_gap = std::max(max_gap, gap);
            f.stats["last_image_gap_s"] = gap;
            f.stats["max_image_gap_s"] = max_gap;
            ++count;
            Json::Value pair;
            pair["image_sdk_ns"] = Json::Int64(f.sdk_ns);
            pair["image_ros_ns"] = Json::Int64(stamp);
            if (f.paired_imu) {
                auto& sample = *f.paired_imu;
                auto sync = clock.snapshot();
                Stamp paired = sample.sdk_ns;
                if (!sync.isNull()) paired += sync["imu_offset_ns"].asInt64() - sync["margin_ns"].asInt64();
                pair["status"] = "SUCCESS";
                pair["paired_imu_sdk_ns"] = Json::Int64(sample.sdk_ns);
                pair["paired_imu_ros_ns"] = Json::Int64(paired);
                pair["raw_pair_delta_ns"] = Json::Int64(sample.sdk_ns - f.sdk_ns);
                pair["mapped_pair_delta_ns"] = Json::Int64(paired - stamp);
                pair["mapping_delta_ns"] = Json::Int64(paired - stamp - sample.sdk_ns + f.sdk_ns);
                pair["paired_gyro_rad_s"] = vector_json(sample.angular_deg, radians);
                pair["paired_accel_m_s2"] = vector_json(sample.acceleration);
            } else pair["status"] = "UNAVAILABLE";
            {
                std::lock_guard<std::mutex> lock(stats_mutex);
                pair["current_imu"] = latest_imu;
            }
            pairs.append(std::move(pair));
        }
        f.stats["frames"] = Json::UInt64(count);
        f.stats["prepare_s"] = f.stats["frame_total_s"] = (steady_ns() - started) * 1e-9;
        timing.add(f.stats, result == Result::frame, last);
        if (evidence) {
            Json::Value row;
            row["captured"] = result == Result::frame;
            row["capture"] = f.stats;
            if (result == Result::frame) {
                row["timestamp_ns"] = Json::Int64(f.stamp_ns);
                row["tracking_state"] = f.tracking_state;
                row["tracking_details"] = f.tracking_details;
                row["confidence"] = f.pose_confidence;
                row["pose_timestamp_ns"] = Json::Int64(f.pose_ns);
                row["raw_pose"] = f.image_pose ? pose_matrix(navigation_pose(*f.image_pose)) : Json::Value();
                row["metrics"] = metrics(f);
                if (!f.settings.isNull()) row["camera_settings"] = f.settings;
            }
            evidence->submit("frame", std::move(row));
        }
        if (steady_ns() - last_diag >= 1000000000) {
            last_diag = steady_ns();
            Json::Value data;
            data["timestamp_ns"] = Json::Int64(last);
            data["capture"] = f.stats;
            data["clock"] = clock.snapshot();
            data["frame_timing"] = timing.snapshot();
            data["frame_imu_timing"] = std::move(pairs);
            pairs = Json::Value(Json::arrayValue);
            {
                std::lock_guard<std::mutex> lock(stats_mutex);
                data["imu"] = imu_stats;
            }
            {
                std::lock_guard<std::mutex> lock(queue_mutex);
                auto& diag = data["publication"];
                diag = publication;
                diag["submitted"] = Json::UInt64(submitted);
                diag["published"] = Json::UInt64(published);
                diag["dropped"] = Json::UInt64(dropped);
                diag["pending"] = int(bool(pending));
            }
            diagnostics->publish(message(data));
        }
        finished = steady_ns();
        if (result == Result::retry) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        std::unique_lock<std::mutex> lock(queue_mutex);
        // A live camera prioritizes freshness. An SVO can wait for publication.
        if (!options.svo.empty()) queue_changed.wait(lock, [&] { return stopped || !pending; });
        if (stopped) break;
        if (pending) ++dropped;
        ++submitted;
        pending = std::move(f);
        queue_changed.notify_all();
    }
}

void Bridge::Impl::publish() {
    for (;;) {
        std::unique_lock<std::mutex> lock(queue_mutex);
        queue_changed.wait(lock, [&] { return stopped || pending; });
        if (!pending || (stopped && (error || options.svo.empty()))) break;
        Frame f = std::move(*pending);
        pending.reset();
        queue_changed.notify_all();
        lock.unlock();
        Stamp started = steady_ns();
        publish_frame(f);
        double duration = (steady_ns() - started) * 1e-9;
        lock.lock();
        ++published;
        publication["last_publish_s"] = duration;
        publication["max_publish_s"] = std::max(publication["max_publish_s"].asDouble(), duration);
    }
}

void Bridge::Impl::publish_frame(const Frame& f) {
    auto l = image(f.left, "mono8", f.stamp_ns, "camera_left_optical_frame");
    auto r = image(f.right, "mono8", f.stamp_ns, "camera_right_optical_frame");
    auto z = image(f.depth, "32FC1", f.stamp_ns, "camera_depth_optical_frame");
    auto ri = camera_info(info, info.right, r, info.baseline_m);
    left->publish(l);
    right->publish(r);
    if (options.publish_color) {
        auto bgr = image(f.bgr, "bgr8", f.stamp_ns, "camera_color_optical_frame");
        color->publish(bgr);
        color_info->publish(camera_info(info, info.left, bgr));
    }
    depth->publish(z);
    left_info->publish(camera_info(info, info.left, l));
    right_info->publish(ri);
    if (!options.sensor_only) {
        if (!f.confidence.empty()) {
            confidence->publish(image(f.confidence, "32FC1", f.stamp_ns, "camera_depth_optical_frame"));
        }
        slam_info->publish(ri);
        slam_depth->publish(z);
        publish_tracking(f, l, z);
    }
}

void Bridge::Impl::publish_tracking(const Frame& f, const Image& l, const Image& z) {
    TrackingResult result;
    Pose raw;
    if (f.image_pose && f.image_pose->matrix().allFinite()) {
        raw = navigation_pose(*f.image_pose);
        raw_odom->publish(odometry(raw, f.stamp_ns));
        result = guard.update(raw, f.stamp_ns, f.pose_confidence);
    } else result.rejection = "tracking_state";
    if (!last_tracking_diag || f.stamp_ns - last_tracking_diag >= 100000000) {
        last_tracking_diag = f.stamp_ns;
        Json::Value diag;
        diag["timestamp_ns"] = Json::Int64(f.stamp_ns);
        diag["state"] = f.tracking_state;
        diag["confidence"] = f.pose_confidence;
        diag["tracking_details"] = f.tracking_details;
        diag["accepted"] = bool(result.accepted);
        diag["rejection_reason"] = result.accepted ? Json::Value() : Json::Value(result.rejection);
        diag["raw_pose"] = result.rejection == "tracking_state" ? Json::Value() : pose_matrix(raw);
        diag["published_pose"] = result.accepted ? pose_matrix(*result.accepted) : Json::Value();
        diag["odom_alignment"] = pose_matrix(guard.alignment());
        tracking->publish(message(diag));
    }
    if (!result.accepted) return;
    Odom msg = odometry(*result.accepted, f.stamp_ns);
    msg.twist.twist.linear.x = result.velocity.x();
    msg.twist.twist.linear.y = result.velocity.y();
    msg.twist.twist.linear.z = result.velocity.z();
    PoseStamped pose;
    pose.header = msg.header;
    pose.pose = msg.pose.pose;
    vio_image->publish(pose);
    vio_fast->publish(pose);
    odom->publish(msg);
    visual_odom->publish(msg);
    TF transforms;
    geometry_msgs::msg::TransformStamped transform;
    transform.header = pose.header;
    transform.child_frame_id = "camera";
    transform.transform.translation.x = pose.pose.position.x;
    transform.transform.translation.y = pose.pose.position.y;
    transform.transform.translation.z = pose.pose.position.z;
    transform.transform.rotation = pose.pose.orientation;
    transforms.transforms.push_back(transform);
    tf->publish(transforms);
    if (result.keyframe) {
        key_odom->publish(msg);
        key_image->publish(l);
        key_depth->publish(z);
    }
}

Bridge::Bridge(std::unique_ptr<Camera> camera, const rclcpp::NodeOptions& options)
    : Node("zed_bridge_node", options), impl_(std::make_unique<Impl>(*this, std::move(camera))) {}

Bridge::~Bridge() {
    try {
        impl_->join();
    } catch (const std::exception& error) {
        RCLCPP_ERROR(get_logger(), "ZED shutdown failed: %s", error.what());
    }
}

void Bridge::start() {
    if (impl_->capture_thread.joinable() || impl_->stopped) {
        throw std::logic_error("ZED bridge already started or stopped");
    }
    impl_->imu_thread = std::thread(&Impl::run, impl_.get(), &Impl::poll);
    impl_->publisher_thread = std::thread(&Impl::run, impl_.get(), &Impl::publish);
    impl_->capture_thread = std::thread(&Impl::run, impl_.get(), &Impl::capture);
}

bool Bridge::running() const { return !impl_->stopped; }

void Bridge::finish() {
    impl_->join();
    if (impl_->error) std::rethrow_exception(impl_->error);
}

}  // namespace tinynav::zed
