#include "backend/ros_output.hpp"

#include <Eigen/Geometry>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tinynav::backend {
namespace {

using Matrix = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;

geometry_msgs::msg::Pose pose_message(const Pose& t) {
    geometry_msgs::msg::Pose out;
    const auto p = t.translation();
    out.position.x = p[0];
    out.position.y = p[1];
    out.position.z = p[2];
    const auto R = t.rotation();
    const auto q = Eigen::Quaterniond(Eigen::Map<const Matrix>(R.val)).normalized();
    out.orientation.x = q.x();
    out.orientation.y = q.y();
    out.orientation.z = q.z();
    out.orientation.w = q.w();
    return out;
}

sensor_msgs::msg::PointCloud2 cloud(const Header& header, bool colored) {
    sensor_msgs::msg::PointCloud2 out;
    out.header = header;
    out.height = 1;
    out.is_dense = true;
    using Field = sensor_msgs::msg::PointField;
    for (const char* name : {"x","y","z","rgb"}) {
        Field f;
        f.name = name;
        f.offset = out.point_step;
        f.datatype = f.name == "rgb" ? Field::UINT32 : Field::FLOAT32;
        f.count = 1;
        out.fields.push_back(f);
        out.point_step += 4;
        if (!colored && out.fields.size() == 3) break;
    }
    return out;
}

void push(sensor_msgs::msg::PointCloud2& msg, const Point& point, std::uint32_t rgb = 0) {
    const float p[] = {float(point[0]), float(point[1]), float(point[2])};
    const auto offset = msg.row_step;
    msg.row_step += msg.point_step;
    msg.data.resize(msg.row_step);
    std::memcpy(msg.data.data() + offset, p, sizeof(p));
    if (msg.point_step == 16)
        std::memcpy(msg.data.data() + offset + 12, &rgb, 4);
    ++msg.width;
}

}  // namespace

Pose decode_pose(const Odom& msg) {
    const auto& p = msg.pose.pose.position;
    const auto& q = msg.pose.pose.orientation;
    const Eigen::Quaterniond orientation(q.w, q.x, q.y, q.z);
    const Point position(p.x, p.y, p.z);
    if (!cv::checkRange(position) || !std::isfinite(orientation.norm()) ||
        std::abs(orientation.norm() - 1) > 1e-2)
        throw std::invalid_argument("Invalid ROS pose");
    cv::Matx33d R;
    Eigen::Map<Matrix> rotation(R.val);
    rotation = orientation.normalized().toRotationMatrix();
    return Pose(R, position);
}

Odom odometry(const Pose& pose, const Header& header, const std::string& child) {
    Odom out;
    out.header = header;
    out.child_frame_id = child;
    out.pose.pose = pose_message(pose);
    return out;
}

Path path_message(const Trajectory& poses, const Header& header) {
    Path path;
    path.header = header;
    path.poses.reserve(poses.size());
    for (const auto& p : poses) {
        geometry_msgs::msg::PoseStamped sample;
        sample.header = header;
        sample.pose = pose_message(p);
        path.poses.push_back(sample);
    }
    return path;
}

Visualization::Visualization(rclcpp::Node& node) {
    using namespace sensor_msgs::msg;
    obstacles_ = node.create_publisher<Grid>("/planning/obstacle_mask", 10);
    occupancy_ = node.create_publisher<Grid>("/planning/occupancy_grid", 10);
    height_ = node.create_publisher<Image>("/planning/height_map", 10);
    footprint_ = node.create_publisher<PointCloud>("/planning/footprint", 10);
    voxels_ = node.create_publisher<PointCloud2>("/planning/occupied_voxels", 10);
    esdf_ = node.create_publisher<PointCloud2>("/planning/occupied_voxels_with_esdf", 10);
    tf_ = node.create_publisher<tf2_msgs::msg::TFMessage>("/tf", 100);
}

void Visualization::publish_transform(const Pose& T, const Header& header) {
    const auto pose = pose_message(T);
    geometry_msgs::msg::TransformStamped stamped;
    stamped.header = header;
    stamped.child_frame_id = "map";
    auto& p = stamped.transform.translation;
    p.x = pose.position.x;
    p.y = pose.position.y;
    p.z = pose.position.z;
    stamped.transform.rotation = pose.orientation;
    tf2_msgs::msg::TFMessage msg;
    msg.transforms.push_back(stamped);
    tf_->publish(msg);
}

void Visualization::publish_grid(const LocalPlanner& planner, const Pose& camera, const Header& header) {
    const double res = planner.resolution;
    const auto origin = planner.origin();
    const cv::Mat& mask = planner.obstacle_mask();
    const cv::Mat& dist = planner.distance_field();
    if (mask.empty() || dist.empty()) return;

    if (obstacles_->get_subscription_count() || occupancy_->get_subscription_count()) {
        Grid grid;
        grid.header = header;
        grid.info.resolution = res;
        grid.info.width = mask.rows;  // Local matrix axis 0 points along world X.
        grid.info.height = mask.cols;
        grid.info.origin.position.x = origin[0];
        grid.info.origin.position.y = origin[1];
        grid.info.origin.position.z = origin[2] + planner.layers * res / 2;
        grid.info.origin.orientation.w = 1;
        grid.data.resize(mask.total());
        auto costs = grid;
        for (int y = 0; y < mask.cols; ++y)
            for (int x = 0; x < mask.rows; ++x) {
                const int i = y * mask.rows + x;
                grid.data[i] = mask.at<uchar>(x, y) ? 100 : 0;
                const float d = dist.at<float>(x, y);
                costs.data[i] = d <= 0 ? 100 : int(std::clamp((1 - d/0.5) * 120, 0., 120.));
            }
        obstacles_->publish(grid);
        occupancy_->publish(costs);
    }
    if (height_->get_subscription_count() || esdf_->get_subscription_count()) {
        cv::Mat scalar(dist.size(), CV_8U), colors;
        for (int x = 0; x < dist.rows; ++x)
            for (int y = 0; y < dist.cols; ++y)
                scalar.at<uchar>(x,y) = std::min(255.f, dist.at<float>(x,y) * 127.5f);
        cv::applyColorMap(scalar, colors, cv::COLORMAP_JET);
        if (height_->get_subscription_count()) {
            Image image;
            image.header = header;
            image.encoding = "bgr8";
            image.width = colors.cols;
            image.height = colors.rows;
            image.step = 3 * image.width;
            image.data.assign(colors.datastart, colors.dataend);
            height_->publish(image);
        }
        if (esdf_->get_subscription_count()) {
            auto msg = cloud(header, true);
            for (int x = 0; x < dist.rows; ++x)
                for (int y = 0; y < dist.cols; ++y)
                    scalar.at<uchar>(x,y) = (1 - std::min(1.f, dist.at<float>(x,y))) * 255;
            cv::applyColorMap(scalar, colors, cv::COLORMAP_JET);
            for (int x = 0; x < dist.rows; ++x)
                for (int y = 0; y < dist.cols; ++y) {
                    const auto color = colors.at<cv::Vec3b>(x,y);
                    push(msg, origin + Point(x,y,2) * res, color[0] | color[1]<<8 | color[2]<<16);
                }
            esdf_->publish(msg);
        }
    }
    if (voxels_->get_subscription_count()) {
        auto msg = cloud(header, false);
        const auto& grid = planner.voxels();
        for (int x = 0; x < grid.size[0]; ++x)
            for (int y = 0; y < grid.size[1]; ++y)
                for (int z = 0; z < grid.size[2]; ++z)
                    if (grid.at<double>(x,y,z) > 0.1) push(msg, origin + Point(x,y,z) * res);
        voxels_->publish(msg);
    }
    if (footprint_->get_subscription_count()) {
        sensor_msgs::msg::PointCloud outline;
        outline.header = header;
        const auto corners = planner.footprint(camera);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j <= 20; ++j) {
                const auto p = corners[i] + (corners[(i+1)%4] - corners[i]) * (j / 20.0);
                geometry_msgs::msg::Point32 point;
                point.x = p[0];
                point.y = p[1];
                point.z = p[2];
                outline.points.push_back(point);
            }
        }
        footprint_->publish(outline);
    }
}

}  // namespace tinynav::backend
