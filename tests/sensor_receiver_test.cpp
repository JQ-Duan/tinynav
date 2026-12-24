#include "frontend/sensors/sensor_receiver.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using tinynav::frontend::SensorReceiver;
using Image = sensor_msgs::msg::Image;
using Imu = sensor_msgs::msg::Imu;
using namespace std::chrono_literals;

void require(bool condition, const char* expression, int line) {
    if (!condition) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
    }
}

#define CHECK(expression) require(static_cast<bool>(expression), #expression, __LINE__)

Image image(std::int32_t seconds) {
    Image message;
    message.header.stamp.sec = seconds;
    message.header.stamp.nanosec = 123'456'789;
    message.header.frame_id = "test_camera_optical";
    message.width = 2;
    message.height = 2;
    message.encoding = "mono8";
    message.is_bigendian = 1;
    message.step = 4;
    message.data = {10, 20, 99, 99, 30, 40, 88, 88};
    return message;
}

Image depth(std::int32_t seconds) {
    auto message = image(seconds);
    message.encoding = "32FC1";
    message.height = 1;
    message.step = 8;
    // Big-endian NaN and 2.5 m. Reception must preserve bytes and endianness.
    message.data = {0x7f, 0xc0, 0x00, 0x00, 0x40, 0x20, 0x00, 0x00};
    return message;
}

Imu imu(std::int32_t seconds) {
    Imu message;
    message.header.stamp.sec = seconds;
    message.header.stamp.nanosec = 123'456'789;
    message.header.frame_id = "test_imu";
    message.orientation_covariance[0] = -1.0;
    message.linear_acceleration.x = 0.25;
    message.linear_acceleration.y = -0.5;
    message.linear_acceleration.z = 9.81;
    message.angular_velocity.x = 0.1;
    message.angular_velocity.y = 0.2;
    message.angular_velocity.z = -0.3;
    return message;
}

class Fixture {
public:
    explicit Fixture(bool reliable = true) {
        rclcpp::NodeOptions options;
        options.use_global_arguments(false);
        options.parameter_overrides({
            rclcpp::Parameter("left_image_topic", "/tinynav_receiver_test/left"),
            rclcpp::Parameter("right_image_topic", "/tinynav_receiver_test/right"),
            rclcpp::Parameter("depth_topic", "/tinynav_receiver_test/depth"),
            rclcpp::Parameter("imu_topic", "/tinynav_receiver_test/imu"),
            rclcpp::Parameter("image_queue_capacity", 2),
            rclcpp::Parameter("imu_queue_capacity", 2),
            rclcpp::Parameter("image_qos_depth", 10),
            rclcpp::Parameter("imu_qos_depth", 32),
            rclcpp::Parameter("image_reliable", reliable),
            rclcpp::Parameter("imu_reliable", reliable),
        });
        receiver = std::make_shared<SensorReceiver>(options);
        source = std::make_shared<rclcpp::Node>("tinynav_receiver_test_source");
        rclcpp::QoS qos(32);
        if (reliable) {
            qos.reliable();
        } else {
            qos.best_effort();
        }
        left = source->create_publisher<Image>("/tinynav_receiver_test/left", qos);
        right = source->create_publisher<Image>("/tinynav_receiver_test/right", qos);
        depth_pub = source->create_publisher<Image>("/tinynav_receiver_test/depth", qos);
        imu_pub = source->create_publisher<Imu>("/tinynav_receiver_test/imu", qos);
        executor.add_node(receiver);
        executor.add_node(source);
        wait([&] {
            return left->get_subscription_count() != 0 &&
                   right->get_subscription_count() != 0 &&
                   depth_pub->get_subscription_count() != 0 &&
                   imu_pub->get_subscription_count() != 0;
        });
    }

    template <typename Predicate>
    void wait(Predicate predicate) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (!predicate()) {
            executor.spin_some();
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("Timed out waiting for ROS test data/discovery");
            }
            std::this_thread::sleep_for(2ms);
        }
    }

    template <typename Message, typename Counter>
    void send(const std::shared_ptr<rclcpp::Publisher<Message>>& publisher,
              const Message& message, Counter counter) {
        const auto expected = counter() + 1;
        publisher->publish(message);
        wait([&] { return counter() >= expected; });
    }

    void send_left(const Image& message) {
        send(left, message, [&] { return receiver->statistics().left_image.received; });
    }
    void send_right(const Image& message) {
        send(right, message, [&] { return receiver->statistics().right_image.received; });
    }
    void send_depth(const Image& message) {
        send(depth_pub, message, [&] { return receiver->statistics().depth.received; });
    }
    void send_imu(const Imu& message) {
        send(imu_pub, message, [&] { return receiver->statistics().imu.received; });
    }

    std::shared_ptr<SensorReceiver> receiver;
    std::shared_ptr<rclcpp::Node> source;
    rclcpp::Publisher<Image>::SharedPtr left, right, depth_pub;
    rclcpp::Publisher<Imu>::SharedPtr imu_pub;
    rclcpp::executors::SingleThreadedExecutor executor;
};

void test_raw_reception_and_eviction() {
    Fixture fixture;
    auto left = image(1);
    auto right = image(2);
    right.header.frame_id = "right_camera_optical";
    auto depth_message = depth(3);
    auto imu_message = imu(-1);
    fixture.send_left(left);
    fixture.send_right(right);
    fixture.send_depth(depth_message);
    fixture.send_imu(imu_message);
    Image::ConstSharedPtr image_out;
    Imu::ConstSharedPtr imu_out;
    CHECK(fixture.receiver->try_pop_left_image(image_out));
    CHECK(*image_out == left);
    CHECK(fixture.receiver->try_pop_right_image(image_out));
    CHECK(*image_out == right);
    CHECK(fixture.receiver->try_pop_depth(image_out));
    CHECK(*image_out == depth_message);
    CHECK(fixture.receiver->try_pop_imu(imu_out));
    CHECK(*imu_out == imu_message);
    CHECK(!fixture.receiver->try_pop_depth(image_out));
    CHECK(!image_out);
    CHECK(!fixture.receiver->try_pop_imu(imu_out));
    CHECK(!imu_out);

    for (std::int32_t stamp = 10; stamp <= 12; ++stamp) {
        fixture.send_left(image(stamp));
        fixture.send_imu(imu(stamp));
    }
    auto statistics = fixture.receiver->statistics();
    CHECK(statistics.left_image.received == 4);
    CHECK(statistics.left_image.dropped == 1);
    CHECK(statistics.left_image.queued == 2);
    CHECK(statistics.imu.dropped == 1);
    CHECK(statistics.imu.queued == 2);
    for (std::int32_t stamp = 11; stamp <= 12; ++stamp) {
        CHECK(fixture.receiver->try_pop_left_image(image_out));
        CHECK(image_out->header.stamp.sec == stamp);
        CHECK(fixture.receiver->try_pop_imu(imu_out));
        CHECK(imu_out->header.stamp.sec == stamp);
    }

    // Transport queues retain arrival order; ordering policy belongs downstream.
    for (std::int32_t stamp : {20, 19, 19}) {
        fixture.send_imu(imu(stamp));
        CHECK(fixture.receiver->try_pop_imu(imu_out));
        CHECK(imu_out->header.stamp.sec == stamp);
    }
    CHECK(fixture.receiver->statistics().imu.rejected == 0);
}

void test_invalid_payloads_and_depth_formats() {
    Fixture fixture;
    auto invalid_image = image(1);
    invalid_image.width = 0;
    fixture.send_left(invalid_image);
    invalid_image = image(2);
    invalid_image.data.resize(3);
    fixture.send_right(invalid_image);
    auto invalid_depth = image(3);
    fixture.send_depth(invalid_depth);
    auto invalid_imu = imu(4);
    invalid_imu.angular_velocity.x = std::numeric_limits<double>::quiet_NaN();
    fixture.send_imu(invalid_imu);
    invalid_imu = imu(5);
    invalid_imu.header.stamp.nanosec = 1'000'000'000;
    fixture.send_imu(invalid_imu);
    invalid_imu = imu(6);
    invalid_imu.linear_acceleration_covariance[0] = -1.0;
    fixture.send_imu(invalid_imu);
    invalid_imu = imu(7);
    invalid_imu.angular_velocity_covariance[0] = -1.0;
    fixture.send_imu(invalid_imu);
    const auto statistics = fixture.receiver->statistics();
    CHECK(statistics.left_image.rejected == 1);
    CHECK(statistics.right_image.rejected == 1);
    CHECK(statistics.depth.rejected == 1);
    CHECK(statistics.imu.rejected == 4);
    CHECK(statistics.left_image.queued == 0);
    CHECK(statistics.right_image.queued == 0);
    CHECK(statistics.depth.queued == 0);
    CHECK(statistics.imu.queued == 0);

    auto integer_depth = depth(6);
    integer_depth.encoding = "16UC1";
    integer_depth.is_bigendian = 0;
    integer_depth.step = 4;
    integer_depth.data = {0xe8, 0x03, 0, 0};
    fixture.send_depth(integer_depth);
    Image::ConstSharedPtr output;
    CHECK(fixture.receiver->try_pop_depth(output));
    CHECK(*output == integer_depth);
}

void test_best_effort_reception() {
    Fixture fixture(false);
    fixture.send_left(image(1));
    fixture.send_right(image(1));
    fixture.send_depth(depth(1));
    fixture.send_imu(imu(1));
    const auto statistics = fixture.receiver->statistics();
    CHECK(statistics.left_image.queued == 1);
    CHECK(statistics.right_image.queued == 1);
    CHECK(statistics.depth.queued == 1);
    CHECK(statistics.imu.queued == 1);
}

void test_invalid_configuration() {
    for (const auto* name : {"image_queue_capacity", "imu_queue_capacity",
                             "image_qos_depth", "imu_qos_depth"}) {
        rclcpp::NodeOptions options;
        options.parameter_overrides({rclcpp::Parameter(name, 0)});
        bool rejected = false;
        try {
            SensorReceiver receiver(options);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        CHECK(rejected);
    }
    rclcpp::NodeOptions options;
    options.parameter_overrides({rclcpp::Parameter("imu_topic", "")});
    bool rejected = false;
    try {
        SensorReceiver receiver(options);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    CHECK(rejected);

    Fixture fixture;
    for (const auto* name : {"left_image_topic", "right_image_topic", "depth_topic",
                             "imu_topic", "image_queue_capacity", "imu_queue_capacity",
                             "image_qos_depth", "imu_qos_depth", "image_reliable",
                             "imu_reliable"}) {
        CHECK(fixture.receiver->describe_parameter(name).read_only);
    }
    const auto change = fixture.receiver->set_parameter(
        rclcpp::Parameter("image_queue_capacity", 5));
    CHECK(!change.successful);
    CHECK(fixture.receiver->get_parameter("image_queue_capacity").as_int() == 2);
}

}  // namespace

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    const std::vector<std::pair<const char*, void (*)()>> tests{
        {"raw ROS reception, FIFO and eviction", test_raw_reception_and_eviction},
        {"invalid payloads and depth formats", test_invalid_payloads_and_depth_formats},
        {"best-effort QoS", test_best_effort_reception},
        {"invalid configuration", test_invalid_configuration},
    };
    std::size_t failed = 0;
    for (const auto& test : tests) {
        try {
            test.second();
            std::cout << "PASS: " << test.first << '\n';
        } catch (const std::exception& error) {
            ++failed;
            std::cerr << "FAIL: " << test.first << ": " << error.what() << '\n';
        }
    }
    rclcpp::shutdown();
    std::cout << tests.size() - failed << '/' << tests.size() << " cases passed\n";
    return failed == 0 ? 0 : 1;
}
