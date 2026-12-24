#include "runtime/color.hpp"
#include "semantics/semantic.hpp"
#ifdef TINYNAV_TENSORRT
#include "infrastructure/inference/tensorrt_session.hpp"
#endif

#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_storage/storage_filter.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <opencv2/imgproc.hpp>
#include <Eigen/Geometry>
#include <iostream>

namespace tinynav::runtime {
namespace {
using Info = sensor_msgs::msg::CameraInfo;
using Image = sensor_msgs::msg::Image;
using TF = tf2_msgs::msg::TFMessage;
const std::string color = "/camera/camera/color/image_raw";
const std::string camera = "/camera/camera/color/camera_info";

template<class T>
T read(const rosbag2_storage::SerializedBagMessage& m) {
    T result;
    rclcpp::SerializedMessage bytes(*m.serialized_data);
    rclcpp::Serialization<T>().deserialize_message(&bytes, &result);
    return result;
}

cv::Mat bgr(Image& msg) {
    int channels = 3;
    int mode = -1;
    if (msg.encoding == "rgb8") mode = cv::COLOR_RGB2BGR;
    else if (msg.encoding == "bgra8") { mode = cv::COLOR_BGRA2BGR; channels = 4; }
    else if (msg.encoding == "rgba8") { mode = cv::COLOR_RGBA2BGR; channels = 4; }
    else if (msg.encoding != "bgr8") throw std::runtime_error("Unexpected RGB encoding " + msg.encoding);
    if (!msg.width || !msg.height || msg.width > INT_MAX || msg.height > INT_MAX ||
        msg.step < std::size_t(msg.width) * channels || msg.data.size() != std::size_t(msg.step) * msg.height)
        throw std::runtime_error("Malformed colour frame");
    cv::Mat view(msg.height,msg.width,CV_8UC(channels),msg.data.data(),msg.step);
    if (mode < 0) return view;
    cv::Mat result;
    cv::cvtColor(view,result,mode);
    return result;
}

struct Calibration {
    std::optional<cv::Matx44d> direct, left, left_optical, rgb, rgb_optical;
    std::optional<cv::Matx44d> common_left, common_color;
    std::optional<cv::Matx33d> K;

    void insert(const geometry_msgs::msg::TransformStamped& t) {
        const auto& from = t.header.frame_id;
        const auto& to = t.child_frame_id;
        std::optional<cv::Matx44d>* dest = nullptr;
        if ((from == "cam_left" && to == "cam_rgb") ||
            (from == "camera_left_optical_frame" && to == "camera_color_optical_frame")) dest = &direct;
        if (from == "camera_link" && to == "camera_infra1_frame") dest = &left;
        if (from == "camera_infra1_frame" && to == "camera_infra1_optical_frame") dest = &left_optical;
        if (from == "camera_link" && to == "camera_color_frame") dest = &rgb;
        if (from == "camera_color_frame" && to == "camera_color_optical_frame") dest = &rgb_optical;
        if (from == "camera" && to == "camera_left_optical_frame") dest = &common_left;
        if (from == "camera" && to == "camera_color_optical_frame") dest = &common_color;
        if (!dest) return;
        const auto& q = t.transform.rotation;
        const auto& p = t.transform.translation;
        Eigen::Quaterniond quat(q.w,q.x,q.y,q.z);
        if (!(std::abs(quat.norm()-1.) < 1e-3)) throw std::runtime_error("Invalid RGB calibration");
        const auto R = quat.normalized().toRotationMatrix();
        auto pose = cv::Matx44d::eye();
        for (int i=0; i<3; ++i) for (int j=0; j<3; ++j) pose(i,j)=R(i,j);
        pose(0,3)=p.x; pose(1,3)=p.y; pose(2,3)=p.z;
        *dest = pose;
        if (!direct && common_left && common_color)
            direct = common_left->inv() * *common_color;
        if (left && left_optical && rgb && rgb_optical)
            direct = (*left * *left_optical).inv() * *rgb * *rgb_optical;
    }
};
}  // namespace

void attach_color(const Options& o, mapping::Builder& builder, std::set<std::int64_t> stamps, Progress progress) {
    rosbag2_cpp::Reader reader;
    reader.open(o.bag);
    std::map<std::string,std::string> wanted{
        {color,"sensor_msgs/msg/Image"}, {camera,"sensor_msgs/msg/CameraInfo"},
        {"/tf_static","tf2_msgs/msg/TFMessage"}, {"/tf","tf2_msgs/msg/TFMessage"}};
    rosbag2_storage::StorageFilter topics;
    std::size_t frames = 0;
    for (auto& item : reader.get_metadata().topics_with_message_count) {
        auto& m = item.topic_metadata;
        if (!wanted.count(m.name) || wanted.at(m.name) != m.type || m.serialization_format != "cdr") continue;
        topics.topics.push_back(m.name);
        if (m.name == color) frames += item.message_count;
    }
    if (!frames) return;
    reader.set_filter(topics);
    std::unique_ptr<infrastructure::InferenceSession> model;
#ifdef TINYNAV_TENSORRT
    const auto path = o.models / "siglip_vit_b_16_webli_image_fp16_aarch64.plan";
    if (!o.pipeline.cpu_orb && std::filesystem::is_regular_file(path))
        model = std::make_unique<infrastructure::TensorRtSession>(path.string());
#endif
    Calibration calibration;
    std::size_t count = 0, saved = 0;
    while (reader.has_next()) {
        auto m = reader.read_next();
        if (m->topic_name == color) {
            auto message = read<Image>(*m);
            if (++count%50 == 0 && progress) progress(90.f + 5.f*count/frames);
            const auto stamp = frontend::sensor_timestamp_ns(message.header.stamp);
            if (!stamps.erase(stamp)) continue;
            const auto image = bgr(message);
            semantics::Embedding semantic;
            if (model) semantic = semantics::encode_image(*model,image);
            builder.color(stamp,image,semantic);
            ++saved;
        } else if (m->topic_name == camera && !calibration.K) {
            const auto info = read<Info>(*m);
            calibration.K = cv::Matx33d(info.k.data());
        } else if (m->topic_name == "/tf_static" || (m->topic_name == "/tf" && !calibration.direct)) {
            for (const auto& t : read<TF>(*m).transforms) calibration.insert(t);
        }
    }
    builder.color_calibration(calibration.K, calibration.direct);
    std::cout << "rgb_keyframes=" << saved << " missing_rgb=" << stamps.size()
              << " rgb_calibrated=" << (calibration.K && calibration.direct) << '\n';
}
}  // namespace tinynav::runtime
