#include "platforms/platform.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tinynav::platforms {
namespace {

using Byte = std::uint8_t;
using Bytes = std::vector<Byte>;
constexpr std::array<Byte,3> wheels{7,8,9};
constexpr Byte broadcast = 0xfe, read_register = 2, sync_write = 0x83;
constexpr Byte model = 3, mode = 33, torque = 40, goal_velocity = 46;

Byte checksum(const Bytes& packet) {
    Byte value = 0;
    for (std::size_t i = 2; i < packet.size(); ++i) value += packet[i];
    return ~value;
}

struct Serial {
    int fd;
    explicit Serial(const std::string& port) : fd(open(port.c_str(), O_RDWR | O_NOCTTY | O_CLOEXEC | O_NONBLOCK)) {
        if (fd < 0) throw std::runtime_error("Cannot open LeKiwi serial device");
    }
    ~Serial() { close(fd); }
    Serial(const Serial&) = delete;
    Serial& operator=(const Serial&) = delete;
};

class LeKiwi final : public Drive {
    Serial serial_;
    std::array<Byte,3> initial_{};

    void send(Byte id, Byte op, const Bytes& args) {
        Bytes packet{0xff, 0xff, id, static_cast<Byte>(args.size()+2), op};
        packet.insert(packet.end(), args.begin(), args.end());
        packet.push_back(checksum(packet));
        if (write(serial_.fd, packet.data(), packet.size()) != static_cast<ssize_t>(packet.size()))
            throw std::runtime_error("LeKiwi serial write failed");
    }

    int query(Byte id, Byte address, Byte count) {
        using namespace std::chrono;
        send(id, read_register, {address, count});
        const auto deadline = steady_clock::now() + milliseconds(100);
        Bytes packet(count+6);
        std::size_t offset = 0;
        while (offset < packet.size()) {
            const auto ms = duration_cast<milliseconds>(deadline - steady_clock::now()).count();
            pollfd port{serial_.fd, POLLIN, 0};
            if (ms <= 0 || poll(&port, 1, static_cast<int>(ms)) <= 0)
                throw std::runtime_error("No response from LeKiwi wheel " + std::to_string(id));
            const auto n = read(serial_.fd, packet.data()+offset, packet.size()-offset);
            if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            if (n <= 0) throw std::runtime_error("LeKiwi serial read failed");
            offset += n;
        }
        if (packet[0] != 0xff || packet[1] != 0xff || packet[2] != id ||
            packet[3] != count+2 || packet[4] || checksum(packet) != 0)
            throw std::runtime_error("Invalid LeKiwi wheel status");
        return count == 1 ? packet[5] : packet[5] | (packet[6] << 8);
    }

    void set_torque(const std::array<Byte,3>& values) {
        Bytes args{torque, 1};
        for (std::size_t i = 0; i < wheels.size(); ++i)
            args.insert(args.end(), {wheels[i], values[i]});
        send(broadcast, sync_write, args);
    }

    void shutdown() noexcept {
        for (int i = 0; i < 3; ++i) {
            try { velocity({}); } catch (...) {}
        }
        try { set_torque(initial_); } catch (...) {}
    }

public:
    explicit LeKiwi(const std::string& port) : serial_(port) {
        termios tty{};
        if (flock(serial_.fd, LOCK_EX | LOCK_NB) < 0 || tcgetattr(serial_.fd, &tty))
            throw std::runtime_error("Invalid or busy LeKiwi serial device");
        cfmakeraw(&tty);
        tty.c_cflag |= CLOCAL | CREAD;
        tty.c_cflag &= ~(CSTOPB | CRTSCTS);
        if (cfsetspeed(&tty, B1000000) || tcsetattr(serial_.fd, TCSANOW, &tty) ||
            tcflush(serial_.fd, TCIFLUSH)) throw std::runtime_error("Cannot configure LeKiwi serial device");
        // Only operate on the three preconfigured STS3215 base wheels. Never
        // change EPROM mode, recalibrate actuators, or address the arm.
        for (std::size_t i = 0; i < wheels.size(); ++i) {
            const auto id = wheels[i];
            if (query(id, model, 2) != 777 || query(id, mode, 1) != 1)
                throw std::runtime_error("Expected STS3215 wheel in velocity mode");
            const int state = query(id, torque, 1);
            if (state > 1) throw std::runtime_error("Unsupported wheel torque state");
            initial_[i] = state;
        }
        try {
            velocity({});
            for (Byte id : wheels)
                if (query(id, goal_velocity, 2) != 0)
                    throw std::runtime_error("Cannot clear wheel velocity");
            set_torque({1,1,1});
            for (Byte id : wheels)
                if (query(id, torque, 1) != 1)
                    throw std::runtime_error("Cannot enable wheel torque");
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~LeKiwi() override { shutdown(); }

    void velocity(Velocity cmd) override {
        const auto ticks = wheel_speeds(cmd);
        Bytes args{goal_velocity, 2};
        for (std::size_t i = 0; i < wheels.size(); ++i) {
            const int raw = std::abs(ticks[i]) | (ticks[i] < 0 ? 0x8000 : 0);
            args.insert(args.end(), {wheels[i], Byte(raw), Byte(raw >> 8)});
        }
        send(broadcast, sync_write, args);
    }
};

}  // namespace

std::unique_ptr<Drive> connect_lekiwi(const std::string& port) {
    if (port.empty()) throw std::invalid_argument("Missing --serial-port");
    return std::make_unique<LeKiwi>(port);
}

}  // namespace tinynav::platforms
