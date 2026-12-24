#pragma once

#include "infrastructure/inference/inference_session.hpp"

#include <memory>
#include <string>

namespace tinynav::infrastructure {

// Loads an engine compatible with the installed TensorRT runtime and GPU.
// Uses profile 0 and maximum shapes unless explicit shapes are supplied.
// Only linear device tensors are supported; no implicit device/format fallback.
class TensorRtSession final : public InferenceSession {
public:
    explicit TensorRtSession(const std::string& engine_path,
                             const std::vector<TensorSpec>& shapes = {});
    ~TensorRtSession() override;
    TensorRtSession(const TensorRtSession&) = delete;
    TensorRtSession& operator=(const TensorRtSession&) = delete;

    std::vector<TensorSpec> inputs() const override;
    TensorMap run(const TensorMap& inputs) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tinynav::infrastructure
