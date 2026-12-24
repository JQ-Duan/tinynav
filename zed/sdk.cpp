#include "camera.hpp"
#include "processing.hpp"

#include <sl/Camera.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace tinynav::zed {
namespace {

// SDK releases differ in which status enums have printable names.
template<class T, class = void>
struct Printable : std::false_type {};
template<class T>
struct Printable<T, std::void_t<decltype(std::declval<std::ostream&>() << std::declval<T>())>>
    : std::true_type {};

template<class T>
std::string label(T value) {
    std::ostringstream stream;
    if constexpr (Printable<T>::value) stream << value;
    else stream << static_cast<int>(value);
    return stream.str();
}

void check(sl::ERROR_CODE result, const std::string& operation) {
    if (result != sl::ERROR_CODE::SUCCESS) {
        throw std::runtime_error("ZED " + operation + " failed: " + label(result));
    }
}

std::string upper(std::string value) {
    for (auto& c : value) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return value;
}

sl::RESOLUTION resolution(const std::string& value) {
    auto name = upper(value);
    using R = sl::RESOLUTION;
    if (name == "VGA") return R::VGA;
    if (name == "SVGA") return R::SVGA;
    if (name == "HD720") return R::HD720;
    if (name == "HD1080") return R::HD1080;
    if (name == "HD1200") return R::HD1200;
    if (name == "HD2K") return R::HD2K;
    throw std::invalid_argument("unknown ZED resolution " + value);
}

sl::DEPTH_MODE depth_mode(const std::string& value) {
    auto name = upper(value);
    using D = sl::DEPTH_MODE;
    if (name == "PERFORMANCE") return D::PERFORMANCE;
    if (name == "QUALITY") return D::QUALITY;
    if (name == "ULTRA") return D::ULTRA;
    if (name == "NEURAL_LIGHT") return D::NEURAL_LIGHT;
    if (name == "NEURAL") return D::NEURAL;
    if (name == "NEURAL_PLUS") return D::NEURAL_PLUS;
    throw std::invalid_argument("unknown ZED depth_mode " + value);
}

sl::POSITIONAL_TRACKING_MODE tracking_mode(const std::string& value) {
    auto name = upper(value);
    using T = sl::POSITIONAL_TRACKING_MODE;
    if (name == "GEN_1") return T::GEN_1;
    if (name == "GEN_2") return T::GEN_2;
    if (name == "GEN_3") return T::GEN_3;
    throw std::invalid_argument("unknown ZED tracking_mode " + value);
}

Lens lens(const sl::CameraParameters& p) {
    return {p.fx, p.fy, p.cx, p.cy};
}

Json::Value lens_json(const sl::CameraParameters& p) {
    Json::Value value;
    value["fx"] = p.fx;
    value["fy"] = p.fy;
    value["cx"] = p.cx;
    value["cy"] = p.cy;
    value["width"] = int(p.image_size.width);
    value["height"] = int(p.image_size.height);
    for (double x : p.disto) value["distortion"].append(x);
    return value;
}

Json::Value transform_json(const sl::Transform& transform) {
    Json::Value value;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) value[i][j] = transform(i,j);
    return value;
}

Json::Value calibration_json(const sl::CalibrationParameters& c) {
    Json::Value value;
    value["left"] = lens_json(c.left_cam);
    value["right"] = lens_json(c.right_cam);
    value["stereo_transform"] = transform_json(c.stereo_transform);
    return value;
}

Triple triple(const sl::float3& data) { return {data.x, data.y, data.z}; }

template<class T, class = void> struct HasCounters : std::false_type {};
template<class T>
struct HasCounters<T, std::void_t<decltype(std::declval<T>().number_frames_encoded),
                                  decltype(std::declval<T>().number_frames_ingested)>> : std::true_type {};

template<class T>
RecordingStatus recording_progress(const T& sdk) {
    RecordingStatus result{sdk.is_recording, sdk.status, 0, 0};
    if constexpr (HasCounters<T>::value) {
        result.encoded = sdk.number_frames_encoded;
        result.ingested = sdk.number_frames_ingested;
    }
    return result;
}

class SdkCamera final : public Camera {
public:
    ~SdkCamera() override {
        if (tracking_) camera_.disablePositionalTracking();
        camera_.close();
    }

    Information open(const Options& options) override {
        options_ = options;
        sl::InitParameters init;
        init.camera_resolution = resolution(options.resolution);
        init.camera_fps = options.fps;
        init.depth_mode = depth_mode(options.depth_mode);
        if (options.sensor_only) init.depth_stabilization = 0;
        init.coordinate_units = sl::UNIT::METER;
        init.coordinate_system = sl::COORDINATE_SYSTEM::IMAGE;
        init.depth_minimum_distance = options.min_depth;
        init.depth_maximum_distance = options.max_depth;
        init.sensors_required = true;
        if (!options.svo.empty()) {
            init.input.setFromSVOFile(options.svo.c_str());
            init.svo_real_time_mode = false;
        }
        check(camera_.open(init), "open");
        if (!options.svo.empty()) camera_.setSVOPosition(0);

        Information result;
        auto& data = result.metadata;
        if (!options.sensor_only) {
            sl::PositionalTrackingParameters params;
            params.mode = tracking_mode(options.tracking_mode);
            params.enable_imu_fusion = true;
            params.enable_area_memory = false;
            params.enable_pose_smoothing = true;
            check(camera_.enablePositionalTracking(params), "enablePositionalTracking");
            tracking_ = true;
            auto& tracking = data["tracking"];
            tracking["mode"] = options.tracking_mode;
            tracking["imu_fusion"] = true;
            tracking["area_memory"] = false;
            tracking["pose_smoothing"] = true;
            tracking["gravity_origin"] = params.set_gravity_as_origin;
            tracking["floor_origin"] = params.set_floor_as_origin;
        } else if (camera_.isPositionalTrackingEnabled()) {
            throw std::runtime_error("SDK tracking unexpectedly enabled in sensor-only mode");
        }
        data["tracking"]["enabled"] = tracking_;
        data["tracking"]["sdk_enabled"] = camera_.isPositionalTrackingEnabled();

        runtime_.confidence_threshold = 95;
        runtime_.texture_confidence_threshold = 100;
        runtime_.enable_fill_mode = false;
        data["runtime_depth"]["confidence_threshold"] = 95;
        data["runtime_depth"]["texture_confidence_threshold"] = 100;
        data["runtime_depth"]["enable_fill_mode"] = false;
        data["depth_stabilization"] = int(init.depth_stabilization);
        data["sensors_required"] = true;
        data["coordinate_system"] = "IMAGE";
        data["units"] = "METER";
        const auto native = camera_.getCameraInformation();
        const auto& config = native.camera_configuration;
        const auto& sensors = native.sensors_configuration;
        data["sdk_version"] = sl::Camera::getSDKVersion().c_str();
        data["serial"] = Json::UInt64(native.serial_number);
        data["model"] = label(native.camera_model);
        data["native_width"] = int(config.resolution.width);
        data["native_height"] = int(config.resolution.height);
        data["fps"] = config.fps;
        data["calibration_rectified"] = calibration_json(config.calibration_parameters);
        data["calibration_raw"] = calibration_json(config.calibration_parameters_raw);
        data["camera_imu_transform"] = transform_json(sensors.camera_imu_transform);
        double accel_rate = sensors.accelerometer_parameters.sampling_rate;
        double gyro_rate = sensors.gyroscope_parameters.sampling_rate;
        data["imu_rates_hz"]["accelerometer"] = accel_rate;
        data["imu_rates_hz"]["gyroscope"] = gyro_rate;
        result.imu_hz = std::max(accel_rate, gyro_rate);
        output_ = sl::Resolution(options.output_width, options.output_height);
        auto calib = camera_.getCameraInformation(output_).camera_configuration.calibration_parameters;
        result.left = lens(calib.left_cam);
        result.right = lens(calib.right_cam);
        result.width = options.output_width ? options.output_width : int(config.resolution.width);
        result.height = options.output_height ? options.output_height : int(config.resolution.height);
        result.baseline_m = calib.getCameraBaseline();
        if (result.baseline_m > 1) result.baseline_m *= .001;
        return result;
    }

    Stamp now() override {
        return camera_.getTimestamp(sl::TIME_REFERENCE::CURRENT).getNanoseconds();
    }

    std::optional<Sample> poll(bool raw) override {
        return sensors(sl::TIME_REFERENCE::CURRENT, raw);
    }

    Result grab(Frame& frame, bool confidence) override {
        Stamp started = steady_ns();
        auto status = camera_.grab(runtime_);
        frame.stats["grab_s"] = (steady_ns() - started)*1e-9;
        frame.stats["grab_status"] = label(status);
        if (status == sl::ERROR_CODE::END_OF_SVOFILE_REACHED) return Result::eof;
        if (status != sl::ERROR_CODE::SUCCESS) return Result::retry;

        frame.sdk_ns = camera_.getTimestamp(sl::TIME_REFERENCE::IMAGE).getNanoseconds();
        frame.paired_imu = sensors(sl::TIME_REFERENCE::IMAGE, false);
        frame.stats["sdk_dropped_frames"] = Json::UInt64(camera_.getFrameDroppedCount());
        frame.stats["sdk_current_fps"] = camera_.getCurrentFPS();
        started = steady_ns();
        auto retrieve = [&](const char* name, sl::Mat& mat, auto source, int type) {
            Stamp before = steady_ns();
            if constexpr (std::is_same_v<decltype(source), sl::VIEW>) {
                check(camera_.retrieveImage(mat, source, sl::MEM::CPU, output_), name);
            } else {
                check(camera_.retrieveMeasure(mat, source, sl::MEM::CPU, output_), name);
            }
            frame.stats[std::string(name) + "_s"] = (steady_ns() - before)*1e-9;
            // ZED rows can be padded. Clone before the next retrieve reuses the buffer.
            void* pixels = type == CV_32FC1 ? static_cast<void*>(mat.getPtr<float>(sl::MEM::CPU))
                                            : static_cast<void*>(mat.getPtr<sl::uchar1>(sl::MEM::CPU));
            if (!pixels) throw std::runtime_error("empty SDK frame");
            return cv::Mat(int(mat.getHeight()), int(mat.getWidth()), type,
                           pixels, mat.getStepBytes(sl::MEM::CPU)).clone();
        };
        frame.depth = retrieve("depth", depth_, sl::MEASURE::DEPTH, CV_32FC1);
        frame.left = retrieve("left", left_, sl::VIEW::LEFT_GRAY, CV_8UC1);
        frame.right = retrieve("right", right_, sl::VIEW::RIGHT_GRAY, CV_8UC1);
        if (confidence) {
            frame.confidence = retrieve("confidence", confidence_, sl::MEASURE::CONFIDENCE, CV_32FC1);
        }
        if (options_.publish_color) {
            auto bgra = retrieve("color", color_, sl::VIEW::LEFT, CV_8UC4);
            cv::cvtColor(bgra, frame.bgr, cv::COLOR_BGRA2BGR);
        }
        if (tracking_) {
            sl::Pose pose;
            Stamp before = steady_ns();
            auto state = camera_.getPosition(pose, sl::REFERENCE_FRAME::WORLD);
            frame.stats["position_s"] = (steady_ns() - before)*1e-9;
            frame.tracking_state = label(state);
            frame.pose_confidence = pose.pose_confidence;
            frame.pose_ns = pose.timestamp.getNanoseconds();
            auto details = camera_.getPositionalTrackingStatus();
            frame.tracking_details["odometry_status"] = label(details.odometry_status);
            frame.tracking_details["tracking_fusion_status"] = label(details.tracking_fusion_status);
            frame.tracking_details["spatial_memory_status"] = label(details.spatial_memory_status);
            if (state == sl::POSITIONAL_TRACKING_STATE::OK) {
                Pose transform = Pose::Identity();
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 4; ++c) transform(r,c) = pose.pose_data(r,c);
                frame.image_pose = transform;
            }
        }
        if (!options_.raw_evidence_dir.empty() && ++frames_ % 30 == 0) {
            auto setting = [&](const char* key, sl::VIDEO_SETTINGS setting) {
                int value = 0;
                auto status = camera_.getCameraSettings(setting, value);
                frame.settings[key]["status"] = label(status);
                frame.settings[key]["value"] = value;
            };
            setting("EXPOSURE", sl::VIDEO_SETTINGS::EXPOSURE);
            setting("GAIN", sl::VIDEO_SETTINGS::GAIN);
            setting("AEC_AGC", sl::VIDEO_SETTINGS::AEC_AGC);
        }
        frame.stats["retrieve_s"] = (steady_ns() - started)*1e-9;
        return Result::frame;
    }

    void start_recording(const std::string& path) override {
        sl::RecordingParameters params(path.c_str(), sl::SVO_COMPRESSION_MODE::H264);
        check(camera_.enableRecording(params), "enableRecording");
    }
    RecordingStatus recording_status() override { return recording_progress(camera_.getRecordingStatus()); }
    void stop_recording() override { camera_.disableRecording(); }

private:
    std::optional<Sample> sensors(sl::TIME_REFERENCE reference, bool raw) {
        sl::SensorsData data;
        if (camera_.getSensorsData(data, reference) != sl::ERROR_CODE::SUCCESS) return {};
        auto& imu = data.imu;
        if (!imu.is_available) return {};
        Sample result;
        result.sdk_ns = imu.timestamp.getNanoseconds();
        result.acceleration = triple(imu.linear_acceleration);
        result.angular_deg = triple(imu.angular_velocity);
        if (options_.svo.empty()) {
            for (int i = 0; i < 9; ++i) {
                result.accel_cov[i] = imu.linear_acceleration_covariance.m[i];
                result.angular_cov_deg[i] = imu.angular_velocity_covariance.m[i];
            }
            if (raw) {
                result.raw = Sample::Raw{triple(imu.linear_acceleration_uncalibrated),
                                         triple(imu.angular_velocity_uncalibrated)};
            }
        }
        return result;
    }

    Options options_;
    sl::Camera camera_;
    sl::RuntimeParameters runtime_;
    sl::Resolution output_;
    sl::Mat left_, right_, depth_, confidence_, color_;
    bool tracking_ = false;
    std::uint64_t frames_ = 0;
};

}  // namespace

std::unique_ptr<Camera> make_camera() { return std::make_unique<SdkCamera>(); }

}  // namespace tinynav::zed
