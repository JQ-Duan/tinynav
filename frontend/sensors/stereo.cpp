#include "frontend/sensors/stereo.hpp"
#include <opencv2/imgproc.hpp>
#include <limits>
#include <stdexcept>

namespace tinynav::frontend {

cv::Size retinify_size(cv::Size camera) {
    if (camera.height < 480 || camera.height > 640 || camera.width < 544 || camera.width > 848)
        return {848,480};
    return camera;
}

void retinify_depth(infrastructure::InferenceSession& engine, PreparedFrame& frame) {
    const auto size = frame.left_gray.size();
    const auto net = retinify_size(size);
    const auto bf = frame.calibration.baseline_m * frame.calibration.left_intrinsics(0,0);
    if (size.empty() || frame.left_gray.type() != CV_8U || frame.right_gray.type() != CV_8U ||
        frame.right_gray.size() != size || !std::isfinite(bf) || bf <= 0)
        throw std::invalid_argument("Invalid stereo input");
    infrastructure::TensorMap input;
    for (const auto& spec : engine.inputs()) {
        if ((spec.name != "left" && spec.name != "right") ||
            spec.shape != std::vector<std::int64_t>{1,net.height,net.width,1})
            throw std::invalid_argument("Retinify requires NHWC stereo inputs");
        auto& tensor = input[spec.name];
        tensor.shape = spec.shape;
        tensor.values.resize(net.area());
        cv::Mat resized, dst(net,CV_32F,tensor.values.data());
        cv::resize(spec.name == "left" ? frame.left_gray : frame.right_gray,resized,net);
        resized.convertTo(dst,CV_32F);
    }
    if (input.size() != 2) throw std::invalid_argument("Missing stereo binding");
    auto outputs = engine.run(input);
    if (outputs.size() != 1) throw std::runtime_error("Expected one disparity map");
    auto& result = outputs.begin()->second;
    infrastructure::validate_tensor(result);
    if (result.values.size() != static_cast<std::size_t>(net.area()))
        throw std::runtime_error("Unexpected Retinify output size");
    cv::Mat disparity;
    cv::resize(cv::Mat(net,CV_32F,result.values.data()),disparity,size);
    disparity *= static_cast<float>(size.width) / net.width;
    frame.depth_valid_mask.create(size,CV_8U);
    frame.depth_meters.create(size,CV_32F);
    for (int y=0; y<size.height; ++y) for (int x=0; x<size.width; ++x) {
        const float d = disparity.at<float>(y,x);
        const float z = d > 0 ? static_cast<float>(bf / d) : 0;
        const bool valid = std::isfinite(z) && z > 0;
        frame.depth_valid_mask.at<uchar>(y,x) = valid ? 255 : 0;
        frame.depth_meters.at<float>(y,x) = valid ? z : std::numeric_limits<float>::quiet_NaN();
    }
    frame.depth_timestamp_ns = frame.timestamp_ns;
}

}  // namespace tinynav::frontend
