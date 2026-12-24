#include "platforms/adapter.hpp"
#include "backend/ros_output.hpp"

#include <geometry_msgs/msg/twist.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>
#include <json/json.h>

#include <chrono>
#include <stdexcept>

namespace tinynav::platforms {
namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Twist = geometry_msgs::msg::Twist;
using String = std_msgs::msg::String;
using Bool = std_msgs::msg::Bool;
using Battery = std_msgs::msg::Float32;

bool fresh(const rclcpp::MessageInfo& info) {
    // Twist has no Header. Reject delayed DDS samples after a blocking RPC,
    // a paused process, or a publisher with a badly skewed system clock.
    const auto stamp = info.get_rmw_message_info().source_timestamp;
    if (stamp <= 0) return false;
    const auto age = std::chrono::system_clock::now().time_since_epoch() -
                     std::chrono::nanoseconds(stamp);
    return age >= -100ms && age <= 400ms;
}

bool navigating(const std::string& json) {
    Json::CharReaderBuilder builder;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    Json::Value state;
    return reader->parse(json.data(), json.data() + json.size(), &state, nullptr) &&
           state.isObject() && state["ready"] == true && state["state"] == "navigating";
}

class Adapter final : public rclcpp::Node {
    backend::Robot robot_;
    std::unique_ptr<Drive> drive_;
    bool moving_{}, active_{}, paused_{}, navigating_{}, standing_{};
    Clock::time_point last_command_, tracked_;
    std::optional<int> last_battery_;
    rclcpp::Publisher<Twist>::SharedPtr output_;
    rclcpp::Publisher<String>::SharedPtr posture_;
    rclcpp::Publisher<Battery>::SharedPtr battery_;
    rclcpp::Subscription<Twist>::SharedPtr input_;
    rclcpp::Subscription<String>::SharedPtr action_, status_;
    rclcpp::Subscription<Bool>::SharedPtr active_sub_, pause_sub_, tracking_;
    rclcpp::Subscription<backend::Path>::SharedPtr path_;
    rclcpp::TimerBase::SharedPtr watchdog_, telemetry_;

    void send(Velocity v) {
        last_command_ = Clock::now();
        auto command = limited(v, robot_);
        if (drive_) drive_->velocity(command);
        moving_ = command.moving();
        if (output_) {
            Twist out;
            out.linear.x = command.x;
            out.linear.y = command.y;
            out.angular.z = command.yaw;
            output_->publish(out);
        }
    }

    void stop() {
        if (moving_) send({});
    }

    void update_telemetry() {
        String status;
        status.data = standing_ ? "standup" : "sitting";
        posture_->publish(status);
        const auto soc = drive_->battery();
        if (!soc || soc == last_battery_) return;
        Battery msg;
        msg.data = *soc;
        battery_->publish(msg);
        last_battery_ = soc;
    }

    void configure_unitree(const Options& options) {
#ifdef TINYNAV_UNITREE
        drive_ = connect_unitree(options.robot, options.network_interface);
#else
        (void)options;
        throw std::runtime_error("Unitree support requires TINYNAV_ENABLE_UNITREE");
#endif
        battery_ = create_publisher<Battery>("/battery", rclcpp::QoS(1).transient_local());
        posture_ = create_publisher<String>("/robot_status", 10);
        telemetry_ = create_wall_timer(1s, [this] { update_telemetry(); });
        action_ = create_subscription<String>("/service/command", 1,
            [this](const String& msg, const rclcpp::MessageInfo& info) {
                if (!fresh(info) || (msg.data != "play stand" && msg.data != "play sit")) return;
                const bool stand = msg.data == "play stand";
                stop();
                if (standing_ == stand) return;
                drive_->posture(stand);
                standing_ = stand;
                update_telemetry();
            });
    }

    void configure_lekiwi(const Options& options) {
#ifdef TINYNAV_LEKIWI
        drive_ = connect_lekiwi(options.serial_port);
#else
        (void)options;
        throw std::runtime_error("LeKiwi support requires TINYNAV_ENABLE_LEKIWI");
#endif
        output_ = create_publisher<Twist>("/lekiwi_control/cmd_vel", 10);
    }

    void configure_simulator() {
        output_ = create_publisher<Twist>("/cmd_vel", 10);
        const auto sticky = rclcpp::QoS(1).transient_local();
        active_sub_ = create_subscription<Bool>("/nav/active", sticky, [this](const Bool& m) {
            active_ = m.data;
            if (!active_) stop();
        });
        pause_sub_ = create_subscription<Bool>("/nav/paused", sticky, [this](const Bool& m) {
            paused_ = m.data;
            if (paused_) stop();
        });
        tracking_ = create_subscription<Bool>("/tinynav/tracking", rclcpp::SensorDataQoS(),
            [this](const Bool& m) {
                tracked_ = m.data ? Clock::now() : Clock::time_point{};
                if (!m.data) stop();
            });
        status_ = create_subscription<String>("/tinynav/navigation_status", sticky,
            [this](const String& m) {
                navigating_ = navigating(m.data);
                if (!navigating_) stop();
            });
        path_ = create_subscription<backend::Path>("/planning/trajectory_path", 1,
            [this](const backend::Path& m) {
                if (!active_ || paused_ || !navigating_ || Clock::now() - tracked_ > 500ms ||
                    m.poses.size() < 2) {
                    stop();
                    return;
                }
                backend::Trajectory path;
                double age{};
                try {
                    age = (now() - rclcpp::Time(m.header.stamp, get_clock()->get_clock_type())).seconds();
                    for (int i = 0; i < 2; ++i) {
                        backend::Odom pose;
                        pose.pose.pose = m.poses[i].pose;
                        path.push_back(backend::decode_pose(pose));
                    }
                } catch (const std::exception&) {
                    stop();
                    return;
                }
                send(trajectory_velocity(path, age, robot_));
            });
    }

public:
    explicit Adapter(const Options& options)
        : Node("tinynav_platform"), robot_(backend::robot_specs(options.robot)) {
        const bool unitree = options.platform == "unitree";
        const bool simulator = options.platform == "simulator";
        if (!unitree && !simulator && options.platform != "lekiwi")
            throw std::invalid_argument("Unknown platform: " + options.platform);
        if (!options.enable_motion) {
            RCLCPP_INFO(get_logger(), "Motion disabled. No device connection or command output.");
            return;
        }
        if (simulator) configure_simulator();
        else {
            if (unitree) configure_unitree(options);
            else configure_lekiwi(options);
            // Hardware consumes the gated command stream from navigation or
            // the Web joystick. A manual trajectory preview cannot command it.
            input_ = create_subscription<Twist>("/cmd_vel", 1,
                [this](const Twist& msg, const rclcpp::MessageInfo& info) {
                    if (!fresh(info)) { stop(); return; }
                    send({msg.linear.x, msg.linear.y, msg.angular.z});
                });
        }
        watchdog_ = create_wall_timer(25ms, [this, simulator] {
            const auto t = Clock::now();
            if (t - last_command_ >= 400ms || (simulator && t - tracked_ > 500ms)) stop();
        });
    }

    ~Adapter() override {
        try { stop(); } catch (...) {}
    }
};

}  // namespace

std::shared_ptr<rclcpp::Node> create_adapter(const Options& options) {
    return std::make_shared<Adapter>(options);
}

}  // namespace tinynav::platforms
