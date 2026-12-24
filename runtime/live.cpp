#include "runtime/live.hpp"
#include "backend/navigation.hpp"
#include "backend/ros_output.hpp"
#include "frontend/sensors/sensor_receiver.hpp"
#include "web/server.hpp"

#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>
#include <opencv2/imgproc.hpp>
#include <json/json.h>

#include <atomic>
#include <csignal>
#include <thread>

namespace tinynav::runtime {
namespace {
using namespace std::chrono_literals;
using Info = sensor_msgs::msg::CameraInfo;
using Imu = sensor_msgs::msg::Imu;
using Image = sensor_msgs::msg::Image;
using Odom = nav_msgs::msg::Odometry;
using String = std_msgs::msg::String;
using Bool = std_msgs::msg::Bool;
using Percent = std_msgs::msg::Float32;
using TF = tf2_msgs::msg::TFMessage;
template<typename T> using Pub = typename rclcpp::Publisher<T>::SharedPtr;
volatile std::sig_atomic_t exiting = 0;
void request_exit(int) { exiting = 1; }

geometry_msgs::msg::Vector3 vector3(const cv::Vec3d& v) {
    geometry_msgs::msg::Vector3 out;
    out.x = v[0];
    out.y = v[1];
    out.z = v[2];
    return out;
}

Odom odometry(const cv::Matx44d& pose, std::int64_t stamp, const std::string& parent = "world",
              const std::string& child = "camera") {
    backend::Header h;
    h.stamp = rclcpp::Time(stamp);
    h.frame_id = parent;
    return backend::odometry(backend::Pose(pose), h, child);
}

Image image(const cv::Mat& mat, const backend::Header& header, const char* encoding) {
    Image result;
    result.header = header;
    result.width = mat.cols;
    result.height = mat.rows;
    result.step = mat.cols * mat.elemSize();
    result.encoding = encoding;
    result.is_bigendian = __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__;
    result.data.reserve(result.step * mat.rows);
    for (int y=0; y<mat.rows; ++y)
        result.data.insert(result.data.end(), mat.ptr(y), mat.ptr(y) + result.step);
    return result;
}

// The executor handles short callbacks and high-rate IMUs. All image
// preparation, inference, calibration changes and localization stay on one
// separate worker, including use of the shared LightGlue context.
class Frontend final : public rclcpp::Node {
    frontend::SensorReceiver& input_;
    Session session_;
    cv::Matx44d extrinsic_;
    std::mutex mutex_;
    Info::ConstSharedPtr left_, right_;
    std::optional<std::string> selection_;
    rclcpp::Subscription<Info>::SharedPtr info_left_, info_right_;
    rclcpp::Subscription<String>::SharedPtr select_;
    rclcpp::TimerBase::SharedPtr imu_timer_;
    Pub<Info> camera_ = create_publisher<Info>("/slam/camera_info",10);
    Pub<Odom> raw_ = create_publisher<Odom>("/slam/odometry",20);
    Pub<Odom> visual_ = create_publisher<Odom>("/slam/odometry_visual",10);
    Pub<Odom> pose_ = create_publisher<Odom>("/slam/keyframe_odom",10);
    Pub<Imu> bias_ = create_publisher<Imu>("/slam/imu_bias",10);
    Pub<Image> depth_ = create_publisher<Image>("/slam/depth",5);
    Pub<Image> disparity_ = create_publisher<Image>("/slam/disparity_vis",5);
    Pub<Image> key_image_ = create_publisher<Image>("/slam/keyframe_image",5);
    Pub<Image> key_depth_ = create_publisher<Image>("/slam/keyframe_depth",5);
    Pub<Odom> fix_ = create_publisher<Odom>("/map/relocalization",10);
    Pub<Odom> alignment_ = create_publisher<Odom>("/tinynav/map_from_world",10);
    Pub<Bool> tracking_ = create_publisher<Bool>("/tinynav/tracking",10);
    Pub<String> data_ = create_publisher<String>("/slam/data",10);
    Pub<TF> tf_ = create_publisher<TF>("/tf",50);
    Pub<String> initial_;
    Pub<Percent> progress_ = create_publisher<Percent>("/mapping/percent",10);

    void tracking(bool status) {
        Bool b;
        b.data = status;
        tracking_->publish(b);
    }

    void predict(const frontend::Prediction& p) {
        auto msg = odometry(p.state.T_world_imu * extrinsic_,p.state.timestamp_ns);
        msg.twist.twist.linear = vector3(camera_velocity(p,extrinsic_));
        msg.twist.twist.angular = vector3(extrinsic_.get_minor<3,3>(0,0).t() * p.angular_velocity_radps);
        raw_->publish(msg);
        auto& pos = msg.pose.pose.position;
        TF transforms;
        auto& t = transforms.transforms.emplace_back();
        t.header = msg.header;
        t.child_frame_id = msg.child_frame_id;
        t.transform.translation = vector3({pos.x,pos.y,pos.z});
        t.transform.rotation = msg.pose.pose.orientation;
        tf_->publish(transforms);
    }

    void output(const frontend::Output& out) {
        const auto& frame = out.frame;
        const auto& v = out.estimate;
        const auto& state = v.state.value();
        const auto& K = frame.calibration.left_intrinsics;
        const auto& pose = v.T_world_camera.value();
        auto msg = odometry(pose,frame.timestamp_ns);
        msg.twist.twist.linear = vector3(state.velocity_world_mps);
        const bool valid = v.status != frontend::VioStatus::ImuOnly;
        tracking(valid);
        Imu bias;
        bias.header = msg.header;
        bias.header.frame_id = frame.imu_frame_id;
        bias.linear_acceleration = vector3(state.bias.accelerometer_mps2);
        bias.angular_velocity = vector3(state.bias.gyroscope_radps);
        bias_->publish(bias);
        Info info;
        info.header = msg.header;
        info.header.frame_id = "camera";
        info.width = frame.calibration.width;
        info.height = frame.calibration.height;
        info.r = {1,0,0,0,1,0,0,0,1};
        for (int i=0; i<3; ++i) for (int j=0; j<3; ++j)
            info.k[3*i+j] = info.p[4*i+j] = K(i,j);
        camera_->publish(info);
        auto depth = image(frame.depth_meters,info.header,"32FC1");
        depth_->publish(depth);
        if (disparity_->get_subscription_count()) {
            cv::Mat disp, scaled, color;
            cv::divide(frame.calibration.baseline_m * K(0,0), frame.depth_meters, disp);
            disp.convertTo(scaled,CV_8U);
            cv::applyColorMap(scaled,color,cv::COLORMAP_PLASMA);
            color.setTo(cv::Scalar::all(0),frame.depth_valid_mask == 0);
            disparity_->publish(image(color,info.header,"bgr8"));
        }
        visual_->publish(msg);
        if (v.keyframe_selected) {
            pose_->publish(msg);
            key_image_->publish(image(frame.left_gray,info.header,"mono8"));
            key_depth_->publish(depth);
        }
        Json::Value packet;
        packet["stats"]["process_cnt"] = Json::UInt64(session_.pipeline.counters().images);
        packet["stats"]["tracking"] = valid;
        auto& metrics = packet["metrics"];
        metrics["num_keyframes"] = Json::UInt64(v.optimization.frame_count);
        metrics["num_tracks"] = Json::UInt64(v.optimization.track_count);
        metrics["num_factors"] = Json::UInt64(v.optimization.factor_count);
        metrics["initial_error"] = v.optimization.initial_error;
        metrics["final_error"] = v.optimization.final_error;
        String data;
        data.data = Json::writeString(Json::StreamWriterBuilder{},packet);
        data_->publish(data);
        if (auto map_pose = session_.locate(out)) {
            fix_->publish(odometry(*map_pose,frame.timestamp_ns,"map"));
            alignment_->publish(odometry(*map_pose * pose.inv(),frame.timestamp_ns,"map",session_.directory()));
        }
    }

public:
    Frontend(frontend::SensorReceiver& input, const Options& o)
        : Node("tinynav_frontend"), input_(input), session_(o),
          extrinsic_(o.pipeline.vio.T_imu_camera.value()) {
        auto& pipeline = session_.pipeline;
        pipeline.odometry = [this](auto& p) { predict(p); };
        pipeline.frame_ready = [this](auto& out) { output(out); };
        pipeline.tracking_lost = [this](const std::string& why) {
            tracking(false);
            RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),2000,"%s",why.c_str());
        };
        info_left_ = create_subscription<Info>("/camera/camera/infra1/camera_info",rclcpp::SensorDataQoS(),
            [this](Info::ConstSharedPtr m) { std::lock_guard guard(mutex_); left_ = std::move(m); });
        info_right_ = create_subscription<Info>("/camera/camera/infra2/camera_info",rclcpp::SensorDataQoS(),
            [this](Info::ConstSharedPtr m) { std::lock_guard guard(mutex_); right_ = std::move(m); });
        const auto qos = rclcpp::QoS(1).transient_local().reliable();
        select_ = create_subscription<String>("/tinynav/map_path",qos,[this](String::ConstSharedPtr m){
            std::lock_guard guard(mutex_);
            selection_ = m->data;
        });
        if (o.command == "live" && !o.map.empty()) {
            initial_ = create_publisher<String>("/tinynav/map_path",qos);
            String map;
            map.data = std::filesystem::canonical(o.map).string();
            initial_->publish(map);
        }
        imu_timer_ = create_wall_timer(2ms,[this] {
            frontend::ImuPtr sample;
            while (input_.try_pop_imu(sample)) session_.pipeline.imu(sample);
        });
    }

    void progress(float percent) {
        Percent value;
        value.data = percent;
        progress_->publish(value);
    }

    void tick() {
        Info::ConstSharedPtr left, right;
        std::optional<std::string> selection;
        {
            std::lock_guard guard(mutex_);
            left = left_;
            right = right_;
            selection.swap(selection_);
        }
        if (selection && *selection != session_.directory()) {
            try {
                session_.select(*selection);
                RCLCPP_INFO(get_logger(),"Localization map: %s",session_.directory().c_str());
            } catch (const std::exception& e) {
                RCLCPP_ERROR(get_logger(),"Localization disabled: %s", e.what());
            }
        }
        if (!left || !right) return;
        auto& pipe = session_.pipeline;
        pipe.calibration(*left,*right);
        frontend::ImagePtr msg;
        auto& images = pipe.images();
        while (input_.try_pop_left_image(msg)) images.push_left(msg);
        while (input_.try_pop_right_image(msg)) images.push_right(msg);
        while (input_.try_pop_depth(msg)) if (pipe.requires_depth()) images.push_depth(msg);
        pipe.drain();
    }

    void stop() { tracking(false); }
};

void spin(const Options& o) {
    auto receiver = std::make_shared<frontend::SensorReceiver>();
    auto node = std::make_shared<Frontend>(*receiver,o);
    auto navigation = std::make_shared<backend::Navigation>(backend::Config{o.robot,o.motion});
    rclcpp::executors::SingleThreadedExecutor sensors, nav;
    sensors.add_node(receiver);
    sensors.add_node(node);
    nav.add_node(navigation);
    std::unique_ptr<web::Server> server;
    if (o.command == "serve") {
        web::Config config;
        config.root = o.root;
        config.site = o.site;
        config.initial_map = o.map;
        config.address = o.address;
        config.port = o.port;
        config.enable_motion = o.motion;
        config.require_depth = o.pipeline.assembler.require_depth;
        config.build = [node,o](const auto& path,const auto& target) {
            auto options = o;
            options.bag = path;
            options.output = target;
            options.map.clear();
            if (process_bag(options,[&](float percent) {
                    if (exiting) throw std::runtime_error("Shutdown during mapping");
                    node->progress(percent);
                }) != 0)
                throw std::runtime_error("Insufficient visual tracking");
        };
        server = std::make_unique<web::Server>(config);
        RCLCPP_INFO(node->get_logger(),"Web http://%s:%d",config.address.c_str(),server->port());
    }
    std::atomic<bool> failed{false};
    std::mutex lock;
    std::exception_ptr error;
    auto run = [&](auto work) {
        try {
            while (!exiting && !failed.load() && rclcpp::ok()) {
                work();
                std::this_thread::sleep_for(1ms);
            }
        } catch (...) {
            std::lock_guard guard(lock);
            error = std::current_exception();
            failed = true;
        }
    };
    std::thread sensor_worker(run,[&]{ sensors.spin_some(3ms); });
    std::thread vision;
    try {
        vision = std::thread(run,[&]{ node->tick(); });
        run([&]{ nav.spin_some(5ms); });
    } catch (...) {
        failed = true;
        sensor_worker.join();
        throw;
    }
    sensor_worker.join();
    if (vision.joinable()) vision.join();
    node->stop();
    nav.spin_some(20ms);
    server.reset();
    if (error) std::rethrow_exception(error);
}
}  // namespace

int live(const Options& options, int argc, char** argv) {
    rclcpp::init(argc,argv,rclcpp::InitOptions(),rclcpp::SignalHandlerOptions::None);
    std::signal(SIGINT,request_exit);
    std::signal(SIGTERM,request_exit);
    try {
        spin(options);
    } catch (...) {
        rclcpp::shutdown();
        throw;
    }
    rclcpp::shutdown();
    return 0;
}
}  // namespace tinynav::runtime
