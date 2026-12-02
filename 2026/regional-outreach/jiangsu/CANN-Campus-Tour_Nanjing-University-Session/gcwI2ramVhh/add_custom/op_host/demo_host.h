#pragma once

#include "acl/acl.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace demo {
constexpr size_t kGuard = 16;
constexpr uint16_t kGuardValue = 0x55AA;

inline void CheckAcl(aclError code, const char* operation)
{
    if (code != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(code));
    }
}

class Session {
public:
    Session()
    {
        CheckAcl(aclInit(nullptr), "aclInit");
        try {
            CheckAcl(aclrtSetDevice(0), "aclrtSetDevice");
            deviceSet_ = true;
            CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");
        } catch (...) {
            Close();
            throw;
        }
    }

    ~Session() { Close(); }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    aclrtStream stream = nullptr;

private:
    void Close()
    {
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceSet_) {
            aclrtResetDevice(0);
        }
        aclFinalize();
    }

    bool deviceSet_ = false;
};

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t elements) : bytes_(elements * sizeof(uint16_t))
    {
        CheckAcl(aclrtMalloc(&address_, bytes_, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
    }

    ~DeviceBuffer() { aclrtFree(address_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    uint8_t* Data() const { return static_cast<uint8_t*>(address_); }

    void Upload(const std::vector<uint16_t>& values)
    {
        if (values.size() != bytes_ / sizeof(uint16_t)) {
            throw std::logic_error("buffer size mismatch");
        }
        CheckAcl(aclrtMemcpy(address_, bytes_, values.data(), bytes_, ACL_MEMCPY_HOST_TO_DEVICE),
                 "aclrtMemcpy H2D");
    }

    std::vector<uint16_t> Download() const
    {
        std::vector<uint16_t> values(bytes_ / sizeof(uint16_t));
        CheckAcl(aclrtMemcpy(values.data(), bytes_, address_, bytes_, ACL_MEMCPY_DEVICE_TO_HOST),
                 "aclrtMemcpy D2H");
        return values;
    }

private:
    void* address_ = nullptr;
    size_t bytes_;
};

template <size_t Rank>
std::array<uint64_t, Rank> ParseShape(char** args)
{
    std::array<uint64_t, Rank> shape{};
    for (size_t axis = 0; axis < Rank; ++axis) {
        const std::string_view token(args[axis]);
        const auto end = token.data() + token.size();
        const auto result = std::from_chars(token.data(), end, shape[axis]);
        if (result.ec != std::errc{} || result.ptr != end) {
            throw std::invalid_argument("shape axes must be non-negative decimal integers");
        }
    }
    return shape;
}

template <size_t Rank>
size_t NumElements(const std::array<uint64_t, Rank>& shape)
{
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
        return 0;
    }
    const uint64_t limit = std::min<uint64_t>(std::vector<uint16_t>().max_size(),
                                             std::numeric_limits<int64_t>::max() / 2) - kGuard;
    uint64_t count = 1;
    for (uint64_t dim : shape) {
        if (dim > limit / count) {
            throw std::overflow_error("tensor element count is too large");
        }
        count *= dim;
    }
    return static_cast<size_t>(count);
}

template <size_t Rank>
void PrintShape(const std::array<uint64_t, Rank>& shape)
{
    std::cout << '[';
    for (size_t axis = 0; axis < Rank; ++axis) {
        if (axis != 0) {
            std::cout << ',';
        }
        std::cout << shape[axis];
    }
    std::cout << ']';
}

inline void CheckBits(size_t index, uint16_t actual, uint16_t expected)
{
    if (actual != expected) {
        throw std::runtime_error("mismatch at index " + std::to_string(index) +
                                 ": actual FP16 bits " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected));
    }
}

inline void CheckGuard(const std::vector<uint16_t>& result, size_t count)
{
    for (size_t i = count; i < result.size(); ++i) {
        CheckBits(i, result[i], kGuardValue);
    }
}
} // namespace demo
