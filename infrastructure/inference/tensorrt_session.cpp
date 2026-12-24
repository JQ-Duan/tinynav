#include "infrastructure/inference/tensorrt_session.hpp"

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#if NV_TENSORRT_MAJOR < 8 || (NV_TENSORRT_MAJOR == 8 && NV_TENSORRT_MINOR < 5)
#error "TinyNav requires TensorRT 8.5 or newer"
#endif

namespace tinynav::infrastructure {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::fprintf(stderr, "TensorRT: %s\n", message);
        }
    }
};

class Stream {
public:
    Stream() { check_cuda(cudaStreamCreate(&value), "Create inference CUDA stream"); }
    ~Stream() {
        // Work may still be queued if an exception interrupted a run.
        cudaStreamSynchronize(value);
        cudaStreamDestroy(value);
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t value{};
};

std::vector<std::int64_t> shape_of(const nvinfer1::Dims& dims) {
    if (dims.nbDims < 0) {
        throw std::runtime_error("TensorRT did not resolve tensor dimensions");
    }
    std::vector<std::int64_t> shape;
    for (int i = 0; i < dims.nbDims; ++i) shape.push_back(dims.d[i]);
    tensor_element_count(shape);
    return shape;
}

std::size_t element_bytes(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT: return sizeof(float);
        case nvinfer1::DataType::kHALF: return sizeof(__half);
        case nvinfer1::DataType::kINT32: return sizeof(std::int32_t);
        case nvinfer1::DataType::kBOOL: return sizeof(std::uint8_t);
#if NV_TENSORRT_MAJOR >= 10
        case nvinfer1::DataType::kINT64: return sizeof(std::int64_t);
#endif
        default: throw std::runtime_error("Unsupported TensorRT tensor data type");
    }
}

template <typename T>
void store_value(std::vector<std::uint8_t>& bytes, std::size_t index, T value) {
    std::memcpy(bytes.data() + index * sizeof(T), &value, sizeof(T));
}

template <typename T>
T load_value(const std::vector<std::uint8_t>& bytes, std::size_t index) {
    T value;
    std::memcpy(&value, bytes.data() + index * sizeof(T), sizeof(T));
    return value;
}

template <typename T>
T checked_integer(float value) {
    const auto wide = static_cast<long double>(value);
    if (!std::isfinite(value) || std::trunc(value) != value ||
        wide < static_cast<long double>(std::numeric_limits<T>::lowest()) ||
        wide > static_cast<long double>(std::numeric_limits<T>::max())) {
        throw std::invalid_argument("Tensor value is not representable by its integer input type");
    }
    return static_cast<T>(value);
}

template <typename T>
float exact_float(T value) {
    const auto result = static_cast<float>(value);
    if (static_cast<long double>(result) != static_cast<long double>(value)) {
        throw std::runtime_error("Integer model output cannot be represented exactly as a host float");
    }
    return result;
}

struct Buffer {
    TensorSpec spec;
    nvinfer1::DataType type;
    bool input;
    std::vector<std::uint8_t> host;
    void* device{};

    Buffer(TensorSpec tensor_spec, nvinfer1::DataType tensor_type, bool is_input)
        : spec(std::move(tensor_spec)), type(tensor_type), input(is_input) {
        const auto count = tensor_element_count(spec.shape);
        const auto width = element_bytes(type);
        if (count > std::numeric_limits<std::size_t>::max() / width) {
            throw std::invalid_argument("TensorRT tensor byte size overflows");
        }
        host.resize(count * width);
        check_cuda(cudaMalloc(&device, host.size()), "Allocate inference tensor");
    }
    ~Buffer() { if (device != nullptr) cudaFree(device); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void encode(const Tensor& tensor) {
        validate_tensor(tensor);
        if (tensor.shape != spec.shape) {
            throw std::invalid_argument("Wrong TensorRT input shape: " + spec.name);
        }
        for (std::size_t i = 0; i < tensor.values.size(); ++i) {
            const float value = tensor.values[i];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Nonfinite TensorRT input: " + spec.name);
            }
            switch (type) {
                case nvinfer1::DataType::kFLOAT: store_value(host, i, value); break;
                case nvinfer1::DataType::kHALF: {
                    const auto half = __float2half_rn(value);
                    if (!std::isfinite(__half2float(half))) {
                        throw std::invalid_argument("TensorRT input overflows FP16: " + spec.name);
                    }
                    store_value(host, i, half);
                    break;
                }
                case nvinfer1::DataType::kINT32:
                    store_value(host, i, checked_integer<std::int32_t>(value)); break;
                case nvinfer1::DataType::kBOOL:
                    if (value != 0.0F && value != 1.0F) {
                        throw std::invalid_argument("Boolean TensorRT input must be zero or one");
                    }
                    store_value(host, i, static_cast<std::uint8_t>(value));
                    break;
#if NV_TENSORRT_MAJOR >= 10
                case nvinfer1::DataType::kINT64:
                    store_value(host, i, checked_integer<std::int64_t>(value)); break;
#endif
                default: throw std::runtime_error("Unsupported TensorRT input type");
            }
        }
    }

    Tensor decode() const {
        Tensor tensor;
        tensor.shape = spec.shape;
        tensor.values.resize(tensor_element_count(spec.shape));
        for (std::size_t i = 0; i < tensor.values.size(); ++i) {
            switch (type) {
                case nvinfer1::DataType::kFLOAT:
                    tensor.values[i] = load_value<float>(host, i); break;
                case nvinfer1::DataType::kHALF:
                    tensor.values[i] = __half2float(load_value<__half>(host, i)); break;
                case nvinfer1::DataType::kINT32:
                    tensor.values[i] = exact_float(load_value<std::int32_t>(host, i)); break;
                case nvinfer1::DataType::kBOOL:
                    tensor.values[i] = load_value<std::uint8_t>(host, i) != 0 ? 1.0F : 0.0F;
                    break;
#if NV_TENSORRT_MAJOR >= 10
                case nvinfer1::DataType::kINT64:
                    tensor.values[i] = exact_float(load_value<std::int64_t>(host, i)); break;
#endif
                default: throw std::runtime_error("Unsupported TensorRT output type");
            }
        }
        return tensor;
    }
};

std::vector<char> read_engine(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open TensorRT engine: " + path);
    const auto length = file.tellg();
    if (length <= 0 || static_cast<std::uintmax_t>(length) >
                           static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("Invalid TensorRT engine size: " + path);
    }
    std::vector<char> bytes(static_cast<std::size_t>(length));
    file.seekg(0);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
        throw std::runtime_error("Cannot read complete TensorRT engine: " + path);
    }
    return bytes;
}

}  // namespace

struct TensorRtSession::Impl {
    // Destruction order keeps logger/runtime/engine alive through context cleanup.
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    std::vector<std::unique_ptr<Buffer>> buffers;
    Stream stream;
    std::vector<TensorSpec> input_specs;

    explicit Impl(const std::string& path, const std::vector<TensorSpec>& shapes) {
        const auto serialized = read_engine(path);
        runtime.reset(nvinfer1::createInferRuntime(logger));
        if (!runtime) throw std::runtime_error("Cannot create TensorRT runtime");
        engine.reset(runtime->deserializeCudaEngine(serialized.data(), serialized.size()));
        if (!engine) {
            throw std::runtime_error("Cannot deserialize TensorRT engine; check GPU/runtime compatibility: " + path);
        }
#if NV_TENSORRT_MAJOR < 10
        if (engine->hasImplicitBatchDimension()) {
            throw std::runtime_error("Only explicit-batch TensorRT engines are supported");
        }
#endif
        context.reset(engine->createExecutionContext());
        if (!context) throw std::runtime_error("Cannot create TensorRT execution context");
        if (engine->getNbOptimizationProfiles() <= 0 ||
            !context->setOptimizationProfileAsync(0, stream.value)) {
            throw std::runtime_error("Cannot select TensorRT optimization profile 0");
        }
        check_cuda(cudaStreamSynchronize(stream.value), "Select inference profile");

        for (int i = 0; i < engine->getNbIOTensors(); ++i) {
            const char* name = engine->getIOTensorName(i);
            if (engine->getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE ||
                engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR ||
                engine->isShapeInferenceIO(name)) {
                throw std::runtime_error("Only linear device execution tensors are supported: " + std::string(name));
            }
            if (engine->getTensorIOMode(name) != nvinfer1::TensorIOMode::kINPUT) continue;
            auto dims = engine->getTensorShape(name);
            bool dynamic = false;
            for (int axis = 0; axis < dims.nbDims; ++axis) dynamic |= dims.d[axis] < 0;
            if (dynamic) dims = engine->getProfileShape(name, 0, nvinfer1::OptProfileSelector::kMAX);
            for (const auto& spec : shapes) {
                if (spec.name != name) continue;
                if (static_cast<int>(spec.shape.size()) != dims.nbDims)
                    throw std::invalid_argument("Unexpected input rank for " + spec.name);
                for (int j = 0; j < dims.nbDims; ++j) {
                    if (spec.shape[j] <= 0 || spec.shape[j] > INT32_MAX)
                        throw std::invalid_argument("Invalid dimension for " + spec.name);
                    dims.d[j] = static_cast<int>(spec.shape[j]);
                }
            }
            auto shape = shape_of(dims);
            if (!context->setInputShape(name, dims)) {
                throw std::runtime_error("Cannot set TensorRT input dimensions: " + std::string(name));
            }
            input_specs.push_back({name, std::move(shape)});
        }
        if (input_specs.empty()) throw std::runtime_error("TensorRT engine has no inputs");

        for (int i = 0; i < engine->getNbIOTensors(); ++i) {
            const char* name = engine->getIOTensorName(i);
            const bool input = engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
            auto buffer = std::make_unique<Buffer>(TensorSpec{name, shape_of(context->getTensorShape(name))},
                                                   engine->getTensorDataType(name), input);
            if (!context->setTensorAddress(name, buffer->device)) {
                throw std::runtime_error("Cannot bind TensorRT tensor: " + std::string(name));
            }
            buffers.push_back(std::move(buffer));
        }
    }

    TensorMap run(const TensorMap& inputs) {
        if (inputs.size() != input_specs.size()) {
            throw std::invalid_argument("TensorRT input names/count do not match engine");
        }
        // Validate and encode every input before queueing GPU work.
        for (auto& buffer : buffers) {
            if (!buffer->input) continue;
            const auto found = inputs.find(buffer->spec.name);
            if (found == inputs.end()) {
                throw std::invalid_argument("Missing TensorRT input: " + buffer->spec.name);
            }
            buffer->encode(found->second);
        }
        try {
            for (auto& buffer : buffers) {
                if (buffer->input) {
                    check_cuda(cudaMemcpyAsync(buffer->device, buffer->host.data(), buffer->host.size(),
                                               cudaMemcpyHostToDevice, stream.value), "Copy inference input");
                }
            }
            if (!context->enqueueV3(stream.value)) {
                throw std::runtime_error("TensorRT execution failed");
            }
            for (auto& buffer : buffers) {
                if (!buffer->input) {
                    check_cuda(cudaMemcpyAsync(buffer->host.data(), buffer->device, buffer->host.size(),
                                               cudaMemcpyDeviceToHost, stream.value), "Copy inference output");
                }
            }
            check_cuda(cudaStreamSynchronize(stream.value), "Complete inference");
        } catch (...) {
            // The same buffers may be reused only after previous GPU work ends.
            cudaStreamSynchronize(stream.value);
            throw;
        }
        TensorMap outputs;
        for (const auto& buffer : buffers) {
            if (!buffer->input) outputs.emplace(buffer->spec.name, buffer->decode());
        }
        return outputs;
    }
};

TensorRtSession::TensorRtSession(const std::string& engine_path, const std::vector<TensorSpec>& shapes)
    : impl_(std::make_unique<Impl>(engine_path,shapes)) {}

TensorRtSession::~TensorRtSession() = default;

std::vector<TensorSpec> TensorRtSession::inputs() const { return impl_->input_specs; }

TensorMap TensorRtSession::run(const TensorMap& inputs) { return impl_->run(inputs); }

}  // namespace tinynav::infrastructure
