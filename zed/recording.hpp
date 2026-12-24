#pragma once

#include "camera.hpp"

#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

namespace tinynav::zed {

std::string json(const Json::Value& value);
Json::Value pose_matrix(const Pose& pose);
Json::Value metrics(const Frame& frame);

// The capture mutex protects this lifecycle and Camera::grab together.
class Recorder {
public:
    explicit Recorder(Camera& camera);
    void start(const std::string& file, double reserve_gib, const Json::Value& metadata);
    void tick(bool grabbed, Stamp now);
    void stop(const std::string& reason);
    const Json::Value& state() const { return state_; }
private:
    void persist() const;
    RecordingStatus update();
    Camera& camera_;
    std::filesystem::path path_, sidecar_;
    Json::Value state_;
    Stamp checked_ = 0, progressed_ = 0;
};

class Evidence {
public:
    Evidence(std::filesystem::path directory, const Json::Value& metadata);
    ~Evidence();
    void submit(const std::string& kind, Json::Value row);
private:
    void write();
    std::filesystem::path directory_;
    std::ofstream stream_;
    std::deque<Json::Value> pending_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool closed_ = false;
    Json::Value counts_, dropped_;
    std::string error_;
    std::thread writer_;
};

}  // namespace tinynav::zed
