#include "frontend/pipeline.hpp"

#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace tinynav::frontend;

int main() {
    cv::setNumThreads(1);
    PipelineConfig config;
    config.vio.T_imu_camera = cv::Matx44d::eye();
    config.cpu_orb = true;
    Pipeline pipe(config);
    sensor_msgs::msg::CameraInfo left;
    left.width = 320;
    left.height = 240;
    left.k = {220,0,160,0,220,120,0,0,1};
    left.p = {220,0,160,0,0,220,120,0,0,0,1,0};
    auto right = left;
    right.p[3] = -13.2;
    pipe.calibration(left, right);
    cv::Mat texture(240,320,CV_8U);
    cv::randu(texture, 0, 256);
    cv::Mat depth(240,320,CV_32F,cv::Scalar(1.5));
    int predictions = 0;
    TimestampNs previous = -1;
    pipe.odometry = [&](const Prediction& p) {
        if (p.state.timestamp_ns <= previous) throw std::runtime_error("Time reversal");
        previous = p.state.timestamp_ns;
        ++predictions;
    };
    std::vector<VioStatus> states;
    pipe.frame_ready = [&](const Output& o) {
        if (!o.estimate.T_world_camera || !o.estimate.state) throw std::runtime_error("Missing pose");
        states.push_back(o.estimate.status);
    };
    for (int ms = 0; ms <= 2150; ms += 5) {
        auto imu = std::make_shared<sensor_msgs::msg::Imu>();
        imu->header.frame_id = "imu";
        imu->header.stamp.sec = 1 + ms / 1000;
        imu->header.stamp.nanosec = ms % 1000 * 1000000;
        imu->linear_acceleration.z = 9.81;
        if (!pipe.imu(imu) || pipe.imu(imu)) throw std::runtime_error("IMU ordering");
        if (ms < 500 || ms % 125) continue;
        auto image = [&](const cv::Mat& m, const char* encoding) {
            auto v = std::make_shared<sensor_msgs::msg::Image>();
            v->header.stamp = imu->header.stamp;
            v->width = m.cols;
            v->height = m.rows;
            v->encoding = encoding;
            v->step = m.step[0];
            v->data.assign(m.data,m.data + v->height * v->step);
            return v;
        };
        auto mono = image(ms == 1500 ? cv::Mat::zeros(texture.size(), CV_8U) : texture, "mono8");
        pipe.images().push_left(mono);
        pipe.images().push_right(mono);
        pipe.images().push_depth(image(depth, "32FC1"));
        pipe.drain();
    }
    const auto& c = pipe.counters();
    std::cerr << c.tracking << " tracked, " << c.waiting << " waiting, " << c.degraded
              << " degraded, " << predictions << " predictions, last event " << c.last_error << '\n';
    if (c.tracking != 4 || c.keyframes == 0 || c.waiting != 2 || c.skipped != 7 ||
        predictions < 20 || c.degraded != 1 || states.size() != 5 ||
        states[0] != VioStatus::Initialized || states[2] != VioStatus::ImuOnly ||
        states.back() != VioStatus::Tracking) return 1;
}
