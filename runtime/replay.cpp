#include "runtime/replay.hpp"

#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_storage/storage_filter.hpp>
#include <algorithm>
#include <map>
#include <iostream>
#include <stdexcept>

namespace tinynav::runtime {
namespace {
using Info = sensor_msgs::msg::CameraInfo;
using Image = sensor_msgs::msg::Image;
using Imu = sensor_msgs::msg::Imu;
const std::string prefix = "/camera/camera/";
const auto left = prefix + "infra1/image_rect_raw";
const auto right = prefix + "infra2/image_rect_raw";
const auto depth = prefix + "depth/image_rect_raw";
const auto imu = prefix + "imu";
const auto info1 = prefix + "infra1/camera_info";
const auto info2 = prefix + "infra2/camera_info";

template<class T>
std::shared_ptr<T> decode(const rosbag2_storage::SerializedBagMessage& m) {
    auto result = std::make_shared<T>();
    rclcpp::SerializedMessage bytes(*m.serialized_data);
    rclcpp::Serialization<T>().deserialize_message(&bytes, result.get());
    return result;
}
}  // namespace

void replay(frontend::Pipeline& pipe, const std::string& directory, Progress progress) {
    rosbag2_cpp::Reader reader;
    reader.open(directory);
    std::map<std::string, std::string> required{
        {left,"Image"}, {right,"Image"}, {depth,"Image"}, {info1,"CameraInfo"},
        {info2,"CameraInfo"}, {imu,"Imu"}};
    if (!pipe.requires_depth()) required.erase(depth);
    rosbag2_storage::StorageFilter filter;
    std::size_t expected = 0;
    for (const auto& topic : reader.get_metadata().topics_with_message_count) {
        const auto& meta = topic.topic_metadata;
        if (!required.count(meta.name) || !topic.message_count) continue;
        if (meta.type != "sensor_msgs/msg/" + required.at(meta.name) || meta.serialization_format != "cdr")
            throw std::runtime_error("Unexpected type or serialization for " + meta.name);
        expected += topic.message_count;
        filter.topics.push_back(meta.name);
        required.erase(meta.name);
    }
    if (!required.empty()) throw std::runtime_error("Bag missing required topic " + required.begin()->first);
    reader.set_filter(filter);
    Info::SharedPtr l, r;
    std::size_t count = 0, bad_imu = 0;
    while (reader.has_next()) {
        auto m = reader.read_next();
        auto& name = m->topic_name;
        if (name == info1 || name == info2) {
            if (name == info1) l = decode<Info>(*m);
            else r = decode<Info>(*m);
            if (l && r) pipe.calibration(*l, *r);
        } else if (name == imu) {
            if (!pipe.imu(decode<Imu>(*m))) ++bad_imu;
        } else if (name == left) pipe.images().push_left(decode<Image>(*m));
        else if (name == right) pipe.images().push_right(decode<Image>(*m));
        else if (name == depth) pipe.images().push_depth(decode<Image>(*m));
        if (l && r) pipe.drain();
        ++count;
        if (progress && count % 100 == 0)
            progress(std::min(100.f, 100.f * count / expected));
    }
    if (bad_imu) std::cerr << "Discarded " << bad_imu << " invalid or unordered IMU messages\n";
    if (progress) progress(100);
}

}  // namespace tinynav::runtime
