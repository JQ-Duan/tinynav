#pragma once

#include <functional>
#include <memory>
#include <string>

namespace tinynav::web {
struct Config {
    std::string root;
    std::string site;
    std::string address{"127.0.0.1"};
    int port{8000};
    bool enable_motion{};
    // Synchronous builder, invoked on a dedicated worker. Throw on failure.
    std::function<void(const std::string&, const std::string&)> build;
    std::string initial_map;
    bool require_depth{true};  // False when replay computes depth from stereo.
};

// Requires a running rclcpp context. Shut the server down before rclcpp.
class Server {
public:
    explicit Server(Config config);
    ~Server();
    int port() const;
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace tinynav::web
