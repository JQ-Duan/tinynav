#include "infrastructure/inference/inference_session.hpp"

#include <limits>
#include <stdexcept>

namespace tinynav::infrastructure {

std::size_t tensor_element_count(const std::vector<std::int64_t>& shape) {
    std::size_t count = 1;
    for (const auto dimension : shape) {
        if (dimension <= 0 || static_cast<std::uint64_t>(dimension) >
                                  std::numeric_limits<std::size_t>::max() / count) {
            throw std::invalid_argument("Tensor dimensions must be positive and fit in memory");
        }
        count *= static_cast<std::size_t>(dimension);
    }
    return count;
}

void validate_tensor(const Tensor& tensor) {
    if (tensor_element_count(tensor.shape) != tensor.values.size()) {
        throw std::invalid_argument("Tensor dimensions do not match its value count");
    }
}

InferenceSession::~InferenceSession() = default;

}  // namespace tinynav::infrastructure
