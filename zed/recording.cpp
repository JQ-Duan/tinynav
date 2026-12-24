#include "recording.hpp"
#include "processing.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace tinynav::zed {
namespace fs = std::filesystem;
namespace {

constexpr double gib = 1073741824.;
Stamp wall_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

void write_json(const fs::path& path, const Json::Value& contents) {
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path);
    output << contents << '\n';
    output.close();
}

Json::Value median(std::vector<float>& values) {
    if (values.empty()) return {};
    auto mid = values.begin() + values.size()/2;
    std::nth_element(values.begin(), mid, values.end());
    return values.size() % 2 ? *mid : (*mid + *std::max_element(values.begin(), mid)) / 2;
}

void increment(Json::Value& counter) {
    counter = Json::UInt64(counter.asUInt64() + 1);
}

}  // namespace

std::string json(const Json::Value& value) {
    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    return Json::writeString(writer, value);
}

Json::Value pose_matrix(const Pose& pose) {
    Json::Value result;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) result[r][c] = pose(r,c);
    return result;
}

Json::Value metrics(const Frame& frame) {
    const auto& gray = frame.left;
    cv::Mat sampled((gray.rows+3)/4, (gray.cols+3)/4, CV_8U);
    std::vector<float> depths, confidence;
    for (int r = 0; r < gray.rows; r += 4) {
        for (int c = 0; c < gray.cols; c += 4) {
            sampled.at<unsigned char>(r/4,c/4) = gray.at<unsigned char>(r,c);
            float depth = frame.depth.at<float>(r,c);
            if (std::isfinite(depth) && depth > 0) {
                depths.push_back(depth);
                if (!frame.confidence.empty()) {
                    float value = frame.confidence.at<float>(r,c);
                    if (std::isfinite(value)) confidence.push_back(value);
                }
            }
        }
    }
    cv::Mat laplacian;
    cv::Laplacian(sampled, laplacian, CV_32F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(laplacian, mean, stddev);
    Json::Value result;
    result["sample_stride"] = 4;
    result["image_shape"].append(gray.rows);
    result["image_shape"].append(gray.cols);
    result["brightness_mean"] = cv::mean(sampled)[0];
    result["laplacian_variance"] = stddev[0] * stddev[0];
    result["depth_valid_fraction"] = double(depths.size()) / sampled.total();
    result["depth_median_m"] = median(depths);
    if (!frame.confidence.empty()) result["depth_confidence_median"] = median(confidence);
    return result;
}

Recorder::Recorder(Camera& camera) : camera_(camera) {
    state_["active"] = false;
    state_["path"] = Json::nullValue;
}

void Recorder::persist() const {
    const auto temporary = sidecar_.string() + ".tmp";
    write_json(temporary, state_);
    fs::rename(temporary, sidecar_);
}

void Recorder::start(const std::string& file, double reserve_gib, const Json::Value& metadata) {
    if (state_["active"].asBool()) throw std::runtime_error("SVO recording already active");
    fs::path path(file);
    if (file.rfind("~/", 0) == 0 && std::getenv("HOME")) {
        path = fs::path(std::getenv("HOME")) / file.substr(2);
    }
    if (!path.is_absolute() || path.extension() != ".svo2") {
        throw std::invalid_argument("use a new absolute .svo2 path");
    }
    if (!(reserve_gib >= 1 && reserve_gib <= 10000)) {
        throw std::invalid_argument("svo_min_free_gib out of range");
    }
    auto sidecar = fs::path(path).replace_extension(".recording.json");
    auto info = fs::path(path).replace_extension(".camera.json");
    fs::create_directories(path.parent_path());
    for (const auto& target : {path, sidecar, info, fs::path(sidecar.string() + ".tmp")}) {
        if (fs::exists(fs::symlink_status(target))) throw std::runtime_error("refusing to overwrite " + target.string());
    }
    if (fs::space(path.parent_path()).available < (reserve_gib+1)*gib) {
        throw std::runtime_error("insufficient free space for recording and reserve");
    }
    camera_.start_recording(path.string());
    try {
        path_ = path;
        sidecar_ = sidecar;
        checked_ = 0;
        progressed_ = steady_ns();
        state_ = Json::Value();
        state_["active"] = true;
        state_["path"] = path.string();
        state_["start_wall"] = wall_ns()*1e-9;
        state_["min_free_gib"] = reserve_gib;
        state_["compression"] = "H264";
        state_["format"] = "SVO2";
        state_["phase"] = "starting";
        state_["frames_encoded"] = state_["frames_ingested"] = state_["frames_grabbed"] = 0;
        state_["recording_progress_verified"] = false;
        state_["bytes"] = Json::UInt64(fs::file_size(path_));
        write_json(info, metadata);
        persist();
    } catch (...) {
        camera_.stop_recording();
        state_["active"] = false;
        throw;
    }
}

RecordingStatus Recorder::update() {
    auto status = camera_.recording_status();
    state_["frames_encoded"] = Json::UInt64(status.encoded);
    state_["frames_ingested"] = Json::UInt64(status.ingested);
    state_["sdk_recording"] = status.recording;
    state_["sdk_status"] = status.status;
    state_["updated_wall"] = wall_ns()*1e-9;
    return status;
}

void Recorder::tick(bool grabbed, Stamp now) {
    if (!state_["active"].asBool()) return;
    if (grabbed) increment(state_["frames_grabbed"]);
    if (now - checked_ < 1000000000) return;
    checked_ = now;
    auto last_encoded = state_["frames_encoded"].asUInt64();
    auto status = update();
    auto size = fs::file_size(path_);
    // Jetson SDK 5 can leave both frame counters at zero while writing valid data.
    if (status.encoded > last_encoded ||
        (status.recording && status.status && size > state_["bytes"].asUInt64())) {
        progressed_ = now;
        state_["phase"] = "recording";
        state_["recording_progress_verified"] = true;
    }
    state_["bytes"] = Json::UInt64(size);
    bool starting = state_["phase"].asString() == "starting";
    if (fs::space(path_.parent_path()).available < state_["min_free_gib"].asDouble()*gib) {
        stop("low_disk");
    } else if (!starting && !status.recording) {
        stop("sdk_recording_stopped");
    } else if (now - progressed_ >= 15000000000LL) {
        stop(starting ? "sdk_startup_timeout" : "sdk_encoder_stalled");
    } else {
        persist();
    }
}

void Recorder::stop(const std::string& reason) {
    if (!state_["active"].asBool()) return;
    update();
    camera_.stop_recording();
    state_["active"] = false;
    state_["phase"] = "stopped";
    state_["end_wall"] = wall_ns()*1e-9;
    state_["stop_reason"] = reason;
    state_["bytes"] = Json::UInt64(fs::file_size(path_));
    persist();
}

Evidence::Evidence(fs::path directory, const Json::Value& metadata) : directory_(std::move(directory)) {
    fs::create_directories(directory_);
    for (const auto* file : {"sdk.jsonl", "metadata.json", "complete.json"}) {
        if (fs::exists(fs::symlink_status(directory_ / file))) {
            throw std::runtime_error("use a new evidence directory");
        }
    }
    Json::Value info;
    info["source"] = "direct_sdk_before_guard_and_ros";
    info["camera"] = metadata;
    info["started_wall_ns"] = Json::Int64(wall_ns());
    write_json(directory_ / "metadata.json", info);
    stream_.exceptions(std::ios::badbit | std::ios::failbit);
    stream_.open(directory_ / "sdk.jsonl");
    writer_ = std::thread(&Evidence::write, this);
}

void Evidence::submit(const std::string& kind, Json::Value row) {
    row["kind"] = kind;
    row["receipt_wall_ns"] = Json::Int64(wall_ns());
    row["receipt_monotonic_ns"] = Json::Int64(steady_ns());
    std::lock_guard<std::mutex> lock(mutex_);
    if (pending_.size() >= 8192) {
        increment(dropped_[kind]);
    } else {
        pending_.push_back(std::move(row));
        wake_.notify_one();
    }
}

void Evidence::write() {
    for (;;) {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [&] { return closed_ || !pending_.empty(); });
        if (pending_.empty()) break;
        Json::Value row = std::move(pending_.front());
        pending_.pop_front();
        lock.unlock();
        auto kind = row["kind"].asString();
        try {
            stream_ << json(row) << '\n';
            if (kind == "frame") stream_.flush();
            increment(counts_[kind]);
        } catch (const std::exception& error) {
            error_ = error.what();
            lock.lock();
            increment(dropped_[kind]);
        }
    }
}

Evidence::~Evidence() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        wake_.notify_one();
    }
    writer_.join();
    try {
        stream_.close();
        Json::Value report;
        report["source"] = "raw_odometry";
        report["counts"] = counts_;
        report["dropped"] = dropped_;
        report["writer_error"] = error_.empty() ? Json::Value() : Json::Value(error_);
        report["complete"] = dropped_.empty() && error_.empty();
        write_json(directory_ / "complete.json", report);
    } catch (const std::exception&) {
        // A missing completion marker also signals an incomplete recording.
    }
}

}  // namespace tinynav::zed
