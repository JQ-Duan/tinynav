#include "platforms/platform.hpp"

#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/go2/sport/sport_client.hpp>
#include <unitree/robot/b2/sport/sport_client.hpp>
#include <unitree/robot/g1/loco/g1_loco_client.hpp>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace tinynav::platforms {
namespace {

using namespace unitree::robot;
using State = unitree_go::msg::dds_::LowState_;

void checked(int result) {
    if (result) throw std::runtime_error("Unitree RPC failed with code " + std::to_string(result));
}

template<class Client>
class Unitree final : public Drive {
    static constexpr bool humanoid = std::is_same_v<Client, g1::LocoClient>;
    Client client_;
    std::shared_ptr<std::atomic<int>> charge_{std::make_shared<std::atomic<int>>(-1)};
    std::unique_ptr<ChannelSubscriber<State>> lowstate_;

public:
    Unitree() {
        client_.SetTimeout(0.5f);
        client_.Init();
        if constexpr (!humanoid) {
            checked(client_.ClassicWalk(true));
            lowstate_ = std::make_unique<ChannelSubscriber<State>>("rt/lowstate");
            lowstate_->InitChannel([level = charge_](const void* data) {
                if (data) level->store(static_cast<const State*>(data)->bms_state().soc());
            }, 1);
        }
    }

    ~Unitree() override {
        try { client_.StopMove(); } catch (...) {}
    }

    void velocity(Velocity v) override {
        if (!v.moving()) checked(client_.StopMove());
        else checked(client_.Move(v.x, v.y, v.yaw));
    }

    void posture(bool stand) override {
        checked(client_.StopMove());
        if constexpr (humanoid) {
            if (stand) {
                checked(client_.Damp());
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }
            // The original SDK2 Python dependency at 800103e uses FSM 706
            // for both Squat2StandUp and StandUp2Squat.
            checked(client_.SetFsmId(706));
        } else if (stand) {
            checked(client_.StandUp());
            checked(client_.BalanceStand());
        } else {
            checked(client_.StandDown());
        }
    }

    std::optional<int> battery() const override {
        const int soc = charge_->load();
        if (soc < 0 || soc > 100) return std::nullopt;
        return soc;
    }
};

}  // namespace

std::unique_ptr<Drive> connect_unitree(const std::string& model, const std::string& interface) {
    if (interface.empty()) throw std::invalid_argument("Missing --network-interface");
    if (model != "go2" && model != "go2w" && model != "b2" && model != "b2w" && model != "g1")
        throw std::invalid_argument("Unsupported Unitree model: " + model);
    ChannelFactory::Instance()->Init(0, interface);
    if (model == "g1") return std::make_unique<Unitree<g1::LocoClient>>();
    if (model == "b2" || model == "b2w") return std::make_unique<Unitree<b2::SportClient>>();
    return std::make_unique<Unitree<go2::SportClient>>();
}

}  // namespace tinynav::platforms
