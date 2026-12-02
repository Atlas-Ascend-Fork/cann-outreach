#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling);
#else
#include "acl/acl.h"
#include "aclrtlaunch_add_custom.h"
#endif

namespace {
constexpr uint32_t TOTAL_LENGTH = 8 * 128;
constexpr uint32_t BLOCK_DIM = 1;
constexpr size_t TENSOR_BYTES = TOTAL_LENGTH * sizeof(uint16_t);
using Buffer = std::vector<uint8_t>;

Buffer ReadBin(const std::string &path)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != static_cast<std::streamoff>(TENSOR_BYTES)) {
        throw std::runtime_error("Invalid file or size: " + path);
    }
    input.seekg(0);
    Buffer result(TENSOR_BYTES);
    if (!input.read(reinterpret_cast<char *>(result.data()), result.size())) {
        throw std::runtime_error("Cannot read " + path);
    }
    return result;
}

void WriteBin(const Buffer &buf)
{
    std::filesystem::create_directories("out");
    std::ofstream output("out/z.bin", std::ios::binary);
    if (!output.write(reinterpret_cast<const char *>(buf.data()), buf.size())) {
        throw std::runtime_error("Cannot write out/z.bin");
    }
}

#ifdef ASCENDC_CPU_DEBUG
struct DeviceBuffers {
    std::array<uint8_t *, 4> data{};
    ~DeviceBuffers()
    {
        for (auto *ptr : data) {
            if (ptr != nullptr) {
                AscendC::GmFree(ptr);
            }
        }
    }
};

void RunAdd(const Buffer &x, const Buffer &y, Buffer &z)
{
    DeviceBuffers storage;
    const std::array<size_t, 4> sizes{TENSOR_BYTES, TENSOR_BYTES, TENSOR_BYTES, sizeof(TOTAL_LENGTH)};
    for (size_t i = 0; i < sizes.size(); ++i) {
        storage.data[i] = static_cast<uint8_t *>(AscendC::GmAlloc(sizes[i]));
        if (storage.data[i] == nullptr) {
            throw std::runtime_error("GmAlloc failed");
        }
    }
    auto &xDev = storage.data[0];
    auto &yDev = storage.data[1];
    auto &zDev = storage.data[2];
    auto &tilingDev = storage.data[3];
    std::memcpy(xDev, x.data(), TENSOR_BYTES);
    std::memcpy(yDev, y.data(), TENSOR_BYTES);
    std::memset(zDev, 0xff, TENSOR_BYTES);
    std::memcpy(tilingDev, &TOTAL_LENGTH, sizeof(TOTAL_LENGTH));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(add_custom, BLOCK_DIM, xDev, yDev, zDev, tilingDev);
    std::memcpy(z.data(), zDev, TENSOR_BYTES);
}
#else
void CheckAcl(aclError result, const char *operation)
{
    if (result != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed (" + std::to_string(result) + ")");
    }
}

struct DeviceSession {
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    std::array<void *, 4> data{};

    ~DeviceSession()
    {
        for (auto *ptr : data) {
            if (ptr != nullptr) {
                aclrtFree(ptr);
            }
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceSet) {
            aclrtResetDevice(0);
        }
        if (initialized) {
            aclFinalize();
        }
    }
};

void RunAdd(const Buffer &x, const Buffer &y, Buffer &z)
{
    DeviceSession session;
    CheckAcl(aclInit(nullptr), "aclInit");
    session.initialized = true;
    CheckAcl(aclrtSetDevice(0), "aclrtSetDevice");
    session.deviceSet = true;
    CheckAcl(aclrtCreateStream(&session.stream), "aclrtCreateStream");
    const std::array<size_t, 4> sizes{TENSOR_BYTES, TENSOR_BYTES, TENSOR_BYTES, sizeof(TOTAL_LENGTH)};
    for (size_t i = 0; i < sizes.size(); ++i) {
        CheckAcl(aclrtMalloc(&session.data[i], sizes[i], ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    }
    const auto xDev = session.data[0];
    const auto yDev = session.data[1];
    const auto zDev = session.data[2];
    const auto tilingDev = session.data[3];

    CheckAcl(aclrtMemcpy(xDev, TENSOR_BYTES, x.data(), TENSOR_BYTES, ACL_MEMCPY_HOST_TO_DEVICE), "copy x");
    CheckAcl(aclrtMemcpy(yDev, TENSOR_BYTES, y.data(), TENSOR_BYTES, ACL_MEMCPY_HOST_TO_DEVICE), "copy y");
    CheckAcl(aclrtMemset(zDev, TENSOR_BYTES, 0xff, TENSOR_BYTES), "initialize output");
    CheckAcl(aclrtMemcpy(tilingDev, sizeof(TOTAL_LENGTH), &TOTAL_LENGTH, sizeof(TOTAL_LENGTH),
                         ACL_MEMCPY_HOST_TO_DEVICE), "copy tiling");
    CheckAcl(ACLRT_LAUNCH_KERNEL(add_custom)(BLOCK_DIM, session.stream, xDev, yDev, zDev, tilingDev),
             "launch add_custom");
    CheckAcl(aclrtSynchronizeStream(session.stream), "aclrtSynchronizeStream");
    CheckAcl(aclrtMemcpy(z.data(), TENSOR_BYTES, zDev, TENSOR_BYTES, ACL_MEMCPY_DEVICE_TO_HOST), "copy z");
}
#endif
} // namespace

int main(int argc, char **argv)
{
    try {
        const auto x = ReadBin(argc > 1 ? argv[1] : "data/x.bin");
        const auto y = ReadBin(argc > 2 ? argv[2] : "data/y.bin");
        const auto golden = ReadBin(argc > 3 ? argv[3] : "data/golden.bin");
        Buffer output(TENSOR_BYTES);
        RunAdd(x, y, output);
        WriteBin(output);

        const auto mismatch = std::mismatch(output.begin(), output.end(), golden.begin());
        if (mismatch.first != output.end()) {
            std::cerr << "test failed at element " << (mismatch.first - output.begin()) / sizeof(uint16_t) << '\n';
            return 1;
        }
        std::cout << "test pass: " << TOTAL_LENGTH << " float16 elements match\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
