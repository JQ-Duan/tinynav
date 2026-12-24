#include "web/internal.hpp"

#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/core/buffers_to_string.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>
#include <atomic>
#include <charconv>
#include <list>
#include <unistd.h>
#include <poll.h>
#include <sstream>
#include <thread>

namespace tinynav::web {
namespace {
namespace beast = boost::beast;
namespace http = beast::http;
namespace ws = beast::websocket;
using tcp = boost::asio::ip::tcp;
using Request = http::request<http::string_body>;

std::string decode(std::string value) {
    std::string out;
    for (std::size_t i = 0; i < value.size(); ++i) {
        unsigned byte = static_cast<unsigned char>(value[i]);
        if (byte == '%') {
            if (i + 2 >= value.size()) throw Error(400, "Bad URL encoding");
            auto end = value.data() + i + 3;
            auto result = std::from_chars(end - 2, end, byte, 16);
            if (result.ec != std::errc{} || result.ptr != end) throw Error(400, "Bad URL encoding");
            i += 2;
        }
        if (byte < 32 || byte == 127 || byte == '\\') throw Error(400, "Invalid URL");
        out += static_cast<char>(byte);
    }
    return out;
}

struct Target {
    std::vector<std::string> parts;
    std::map<std::string, std::string> query;
    explicit Target(const std::string& url) {
        if (url.empty() || url[0] != '/') throw Error(400, "Invalid request target");
        auto q = url.find('?');
        std::stringstream path(url.substr(0, q));
        std::string part;
        while (std::getline(path, part, '/')) {
            if (part.empty()) continue;
            auto name = decode(part);
            if (name.front() == '.' || name.find('/') != std::string::npos)
                throw Error(400, "Invalid path component");
            parts.push_back(std::move(name));
        }
        if (q == std::string::npos) return;
        std::stringstream args(url.substr(q + 1));
        while (std::getline(args, part, '&')) {
            auto pos = part.find('=');
            if (pos != std::string::npos) query[decode(part.substr(0, pos))] = decode(part.substr(pos + 1));
        }
    }
};

void check_origin(const Request& req, const tcp::socket& socket) {
    auto host = req[http::field::host].to_string();
    auto origin = req[http::field::origin].to_string();
    if (!origin.empty() && origin != "http://" + host && origin != "https://" + host)
        throw Error(403, "Use the TinyNav site on this server");
    // Originless clients include the native Dart application.
    if (!origin.empty()) {
        auto address = socket.local_endpoint().address().to_string();
        if (address.find(':') != std::string::npos) address = "[" + address + "]";
        const auto port = ":" + std::to_string(socket.local_endpoint().port());
        if (host != address && host != address + port &&
            !(socket.local_endpoint().address().is_loopback() &&
              (host == "localhost" || host == "localhost" + port)))
            throw Error(403, "Unexpected server hostname");
    }
}

void stream(ws::stream<tcp::socket&>& channel, const Request& req, Target& url, App& app,
            const std::atomic<bool>& running) {
    const auto& name = url.parts[1];
    std::shared_ptr<Preview> preview;
    if (name == "preview") preview = app.preview(url.query["topic"], url.query["quality"]);
    else if (name != "teleop" && name != "status" && name != "planning" && name != "map-update"
             && name != "pose" && name != "nav-progress") throw Error(404, "Unknown stream");
    channel.read_message_max(4096);
    channel.accept(req);
    struct Release {
        App& app;
        const void* token;
        ~Release() { app.release(token); }
    } release{app, &channel};
    channel.binary(bool(preview));
    const int period = name == "status" ? 1000 : name == "planning" ? 200 :
                       name == "map-update" ? 2000 : name == "teleop" ? 100 : 50;
    std::string last;
    while (running) {
        if (name != "teleop") {
            std::string data;
            if (preview) {
                std::lock_guard guard(preview->lock);
                data = preview->jpeg;
            } else {
                data = app.snapshot(name);
            }
            if (!data.empty() && (data != last || name == "status" || name == "planning" || preview)) {
                channel.write(boost::asio::buffer(data));
                last = std::move(data);
            }
        }
        pollfd p{channel.next_layer().native_handle(), POLLIN, 0};
        int ready = ::poll(&p, 1, period);
        if (ready < 0 || (p.revents & (POLLERR | POLLHUP | POLLNVAL))) break;
        if (ready == 0) continue;
        beast::flat_buffer message;
        channel.read(message);
        if (name != "teleop" || !channel.got_text()) break;
        try {
            app.teleop(&channel, parse(beast::buffers_to_string(message.data())));
        } catch (const Error& e) {
            Value body;
            body["detail"] = e.what();
            channel.write(boost::asio::buffer(encode(body)));
            break;
        }
    }
}

void serve(tcp::socket socket, App& app, const std::atomic<bool>& running) {
    timeval timeout{4, 0};
    for (int opt : {SO_RCVTIMEO, SO_SNDTIMEO})
        ::setsockopt(socket.native_handle(), SOL_SOCKET, opt, &timeout, sizeof(timeout));
    beast::flat_buffer buffer;
    http::request_parser<http::string_body> parser;
    parser.body_limit(64 * 1024);
    http::read(socket, buffer, parser);
    auto req = parser.release();
    http::response<http::string_body> res{http::status::ok, req.version()};
    res.keep_alive(false);
    res.set(http::field::content_type, "application/json; charset=utf-8");
    res.set(http::field::cache_control, "no-store");
    res.set("X-Content-Type-Options", "nosniff");
    try {
        check_origin(req, socket);
        Target url(req.target().to_string());
        if (ws::is_upgrade(req) && url.parts.size() == 2 && url.parts[0] == "ws") {
            ws::stream<tcp::socket&> channel(socket);
            stream(channel, req, url, app, running);
            return;
        }
        auto response = app.route(req.method_string().to_string(), url.parts, req.body());
        res.set(http::field::content_type, response.type);
        res.body() = std::move(response.body);
    } catch (const Error& e) {
        if (!socket.is_open()) return;
        res.result(e.status);
        Value body;
        body["detail"] = e.what();
        res.body() = encode(body);
    } catch (const std::exception&) {
        if (!socket.is_open()) return;
        res.result(500);
        res.body() = R"({"detail":"Operation failed"})";
    }
    res.prepare_payload();
    http::write(socket, res);
}
}  // namespace

struct Server::Impl {
    boost::asio::io_context io;
    tcp::acceptor listener;
    App app;
    std::atomic<bool> running{true};
    std::thread thread;

    explicit Impl(const Config& c)
        : listener(io, {boost::asio::ip::make_address(c.address), static_cast<unsigned short>(c.port)}),
          app(c) {
        listener.non_blocking(true);
        thread = std::thread([this]{ accept(); });
    }

    void accept() {
        // Keep an independent descriptor until each worker has joined. An incomplete
        // HTTP request or a stalled WebSocket must not block process shutdown.
        struct Client {
            int fd{-1};
            std::future<void> request;
            ~Client() { if (fd >= 0) ::close(fd); }
        };
        std::list<Client> workers;
        while (running) {
            app.tick();
            workers.remove_if([](auto& f) {
                return !f.request.valid() || f.request.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
            });
            pollfd p{listener.native_handle(), POLLIN, 0};
            if (::poll(&p, 1, 100) <= 0) continue;
            beast::error_code error;
            auto socket = listener.accept(error);
            if (error || workers.size() >= 32) continue;
            try {
                auto& client = workers.emplace_back();
                client.fd = ::dup(socket.native_handle());
                if (client.fd < 0) continue;
                client.request = std::async(std::launch::async, serve, std::move(socket),
                                            std::ref(app), std::cref(running));
            } catch (const std::system_error&) {
                // Refuse additional clients if no worker can be created.
            }
        }
        for (auto& client : workers)
            if (client.fd >= 0) ::shutdown(client.fd, SHUT_RDWR);
        // Futures join all active requests before the application is destroyed.
    }
    ~Impl() {
        running = false;
        thread.join();
    }
};

Server::Server(Config config) {
    if (config.port < 0 || config.port > 65535) throw std::invalid_argument("Invalid web port");
    impl_ = std::make_unique<Impl>(config);
}
Server::~Server() = default;
int Server::port() const { return impl_->listener.local_endpoint().port(); }
}  // namespace tinynav::web
