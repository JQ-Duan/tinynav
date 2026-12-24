#include "frontend/sensors/stereo.hpp"
#include <stdexcept>

using namespace tinynav;

struct Stereo : infrastructure::InferenceSession {
    std::vector<infrastructure::TensorSpec> inputs() const override {
        return {{"right",{1,480,848,1}},{"left",{1,480,848,1}}};
    }
    infrastructure::TensorMap run(const infrastructure::TensorMap& in) override {
        if (in.at("left").values.at(0) != 64 || in.at("right").values.at(0) != 128)
            throw std::runtime_error("Stereo order or intensity scale");
        std::vector<float> values(848*480,21.2f);
        values[0]=values[1]=values[848]=values[849]=-1;
        return {{"disp",{{1,480,848},values}}};
    }
};

int main() {
    Stereo stereo;
    frontend::PreparedFrame f;
    f.left_gray = cv::Mat(270,480,CV_8U,cv::Scalar(64));
    f.right_gray = cv::Mat(270,480,CV_8U,cv::Scalar(128));
    f.calibration.baseline_m = .1;
    f.calibration.left_intrinsics(0,0) = 240.;
    frontend::retinify_depth(stereo,f);
    if (f.depth_valid_mask.at<uchar>(0,0) || !std::isnan(f.depth_meters.at<float>(0,0))) return 1;
    if (!f.depth_valid_mask.at<uchar>(2,2) || std::abs(f.depth_meters.at<float>(2,2)-2.f)>1e-5) return 1;
    if (frontend::retinify_size({640,480}) != cv::Size(640,480)) return 1;
    frontend::ImuBuffer buffer;
    frontend::FrameAssemblerConfig config;
    config.require_depth = false;
    frontend::FrameAssembler assembler(buffer,config);
    auto sensor = std::make_shared<sensor_msgs::msg::Imu>();
    sensor->header.stamp.sec = 2;
    sensor->header.frame_id = "imu";
    buffer.push(sensor);
    auto camera = std::make_shared<sensor_msgs::msg::Image>();
    camera->header.stamp.sec = 2;
    assembler.push_left(camera);
    assembler.push_right(camera);
    auto result = assembler.peek_frame();
    return (!result.frame || result.frame->depth) ? 1 : 0;
}
