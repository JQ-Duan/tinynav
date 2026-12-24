#include "platforms/platform.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#ifdef TINYNAV_LEKIWI
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <future>
#include <vector>
#endif

namespace {
using namespace tinynav::platforms;
using namespace tinynav::backend;

void check(bool condition, const char* error) {
    if (!condition) throw std::runtime_error(error);
}

void test_commands() {
    const auto robot = robot_specs("pi_plus");
    const cv::Matx33d R(0,0,1, -1,0,0, 0,-1,0);
    const Trajectory path{Pose(R,{0,0,0}), Pose(R,{0.2,0,0})};
    check(trajectory_velocity(path, 0, robot).x == 0.2, "Invalid simulator speed");
    check(!trajectory_velocity(path, 0.6, robot).moving(), "Stale simulator trajectory");
    check(!trajectory_velocity({}, 0, robot).moving(), "Missing simulator trajectory");
    const Trajectory spin{Pose(R,{0,0,0}), Pose(cv::Vec3d(0,0,0.2)) * path[0]};
    check(std::abs(trajectory_velocity(spin, 0, robot).yaw - 0.2) < 1e-9, "Turn direction");
    const auto v = limited({2,-2,1}, robot);
    check(v.yaw == 0.6 && std::abs(std::hypot(v.x,v.y)-0.3) < 1e-12, "Velocity limits");
    check(!limited({1,std::numeric_limits<double>::quiet_NaN(),0}, robot).moving(), "NaN command");
    check(wheel_speeds({0.1,0,0}) == std::array<int,3>{-1129,0,1129}, "Wheel velocity");
    check(wheel_speeds({0,0,1}) == std::array<int,3>{1630,1630,1630}, "Wheel yaw");
    check(wheel_speeds({1,0,0}) == std::array<int,3>{-3000,0,3000}, "Wheel scaling");
}

#ifdef TINYNAV_LEKIWI
// Exercise the serial protocol on a private pseudo-terminal. No device name
// from the environment or from command line arguments is accepted by the test.
using Bytes = std::vector<unsigned char>;

void emulate(int fd) {
    int velocity_count = 0;
    bool armed = false;
    for (;;) {
        Bytes packet;
        do {
            pollfd ready{fd, POLLIN, 0};
            check(poll(&ready, 1, 1200) > 0, "Missing wheel request");
            unsigned char byte;
            check(read(fd, &byte, 1) == 1, "Missing wheel byte");
            packet.push_back(byte);
        } while (packet.size() < 4 || packet.size() < std::size_t(packet[3])+4);
        unsigned char sum = 0;
        for (std::size_t i = 2; i < packet.size(); ++i) sum += packet[i];
        check(sum == 255 && packet[0] == 255 && packet[1] == 255, "Wheel checksum");
        const auto addr = packet.at(5);
        if (packet[4] == 2) {
            check(packet[2] >= 7 && packet[2] <= 9, "Unexpected servo");
            const int value = addr == 3 ? 777 : addr == 33 ? 1 : addr == 40 ? int(armed) : 0;
            Bytes reply{255,255,packet[2],static_cast<unsigned char>(packet[6]+2),0,
                        static_cast<unsigned char>(value)};
            if (packet[6] == 2) reply.push_back(value >> 8);
            unsigned char checksum = 255;
            for (std::size_t i = 2; i < reply.size(); ++i) checksum -= reply[i];
            reply.push_back(checksum);
            check(write(fd,reply.data(),reply.size()) == ssize_t(reply.size()), "Wheel response");
        } else {
            check(packet[2] == 254 && packet[4] == 131, "Expected sync write");
            if (addr == 40) {
                armed = packet[8];
                if (!armed) {
                    check(velocity_count >= 5, "Missing stop");
                    return;
                }
            } else {
                check(addr == 46 && packet[7] == 7 && packet[10] == 8 && packet[13] == 9,
                      "Wheel order");
                const int left = packet[8] | packet[9] << 8;
                const int right = packet[14] | packet[15] << 8;
                if (velocity_count == 1)
                    check(armed && left == (1129 | 0x8000) && right == 1129, "Wrong wheel command");
                else check(left == 0 && right == 0, "Missing zero");
                ++velocity_count;
            }
        }
    }
}

void test_serial() {
    int master = posix_openpt(O_RDWR | O_NOCTTY);
    check(master >= 0 && grantpt(master) == 0 && unlockpt(master) == 0, "Cannot create test PTY");
    const std::string port(ptsname(master));
    const auto keep_open = open(port.c_str(), O_RDONLY | O_NOCTTY);
    auto worker = std::async(std::launch::async, emulate, master);
    {
        auto drive = connect_lekiwi(port);
        drive->velocity({0.1,0,0});
    }
    worker.get();
    close(keep_open);
    close(master);
}
#endif

}  // namespace

int main() {
    try {
        test_commands();
#ifdef TINYNAV_LEKIWI
        test_serial();
#endif
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
