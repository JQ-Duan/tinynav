#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace tinynav::infrastructure {

// Owned, row-major host values. Small integer indices and masks are represented
// exactly as floats; adapters must reject integers that would lose precision.
struct Tensor {
    std::vector<std::int64_t> shape;
    std::vector<float> values;
};

using TensorMap = std::map<std::string, Tensor>;

struct TensorSpec {
    std::string name;
    // Concrete input dimensions selected by the session.
    std::vector<std::int64_t> shape;
};

std::size_t tensor_element_count(const std::vector<std::int64_t>& shape);
void validate_tensor(const Tensor& tensor);

// Each session is serialized by its caller. Results own their host storage.
class InferenceSession {
public:
    virtual ~InferenceSession();
    virtual std::vector<TensorSpec> inputs() const = 0;
    virtual TensorMap run(const TensorMap& inputs) = 0;
};

}  // namespace tinynav::infrastructure
