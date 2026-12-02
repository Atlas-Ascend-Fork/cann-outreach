/**
 * @file acl_runner.cpp
 * @brief 验证辅助工具：用 ACL 执行 atc 生成的单算子 om，完成 bin -> om -> bin 的数据搬运
 *
 * 该文件只服务于验证环节（不属于算子交付件），由 scripts/run_add_custom.sh 现场编译：
 *   g++ -std=c++17 -O2 -I${ACL_INC_DIR} scripts/acl_runner.cpp -o build_out/bin/acl_runner \
 *       -L${ACL_LIB_DIR} -lascendcl
 *
 * 用法：
 *   acl_runner <model.om> <input_x.bin> <input_y.bin> <output_z.bin>
 *
 * 退出码：0 成功；非 0 失败（stderr 打印失败步骤）。
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "acl/acl.h"

namespace {

constexpr int32_t kDeviceId = 0;

bool ReadFile(const std::string &path, std::vector<char> &buffer)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        printf("[ERROR] 打不开文件: %s\n", path.c_str());
        return false;
    }
    const std::streamsize size = in.tellg();
    in.seekg(0, std::ios::beg);
    buffer.resize(static_cast<size_t>(size));
    if (size > 0 && !in.read(buffer.data(), size)) {
        printf("[ERROR] 读取文件失败: %s\n", path.c_str());
        return false;
    }
    return true;
}

bool WriteFile(const std::string &path, const void *data, size_t size)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        printf("[ERROR] 无法写出文件: %s\n", path.c_str());
        return false;
    }
    out.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
    return out.good();
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc != 5) {
        printf("Usage: %s <model.om> <input_x.bin> <input_y.bin> <output_z.bin>\n", argv[0]);
        return 1;
    }
    const std::string omPath = argv[1];
    const std::string xPath = argv[2];
    const std::string yPath = argv[3];
    const std::string zPath = argv[4];

    // 资源句柄统一在末尾释放
    bool aclInited = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    uint32_t modelId = 0;
    bool modelLoaded = false;
    aclmdlDesc *desc = nullptr;
    aclmdlDataset *inputDataset = nullptr;
    aclmdlDataset *outputDataset = nullptr;
    std::vector<void *> inputDevPtrs;
    std::vector<void *> outputDevPtrs;
    std::vector<aclDataBuffer *> dataBuffers;
    int ret = 0;

    do {
        if (aclInit(nullptr) != ACL_SUCCESS) {
            printf("[ERROR] aclInit 失败\n");
            ret = 1;
            break;
        }
        aclInited = true;
        if (aclrtSetDevice(kDeviceId) != ACL_SUCCESS) {
            printf("[ERROR] aclrtSetDevice 失败（设备 %d 不可用？）\n", kDeviceId);
            ret = 1;
            break;
        }
        deviceSet = true;
        if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
            printf("[ERROR] aclrtCreateStream 失败\n");
            ret = 1;
            break;
        }

        if (aclmdlLoadFromFile(omPath.c_str(), &modelId) != ACL_SUCCESS) {
            printf("[ERROR] 加载 om 失败: %s\n", omPath.c_str());
            ret = 1;
            break;
        }
        modelLoaded = true;
        desc = aclmdlCreateDesc();
        if (desc == nullptr || aclmdlGetDesc(desc, modelId) != ACL_SUCCESS) {
            printf("[ERROR] 获取模型描述失败\n");
            ret = 1;
            break;
        }

        const size_t numInputs = aclmdlGetNumInputs(desc);
        const size_t numOutputs = aclmdlGetNumOutputs(desc);
        printf("[INFO] 模型输入 %zu 个，输出 %zu 个\n", numInputs, numOutputs);
        if (numInputs != 2 || numOutputs != 1) {
            printf("[ERROR] AddCustom 应为 2 输入 1 输出，当前 om 不匹配\n");
            ret = 1;
            break;
        }

        // ---------------- 输入 ----------------
        inputDataset = aclmdlCreateDataset();
        if (inputDataset == nullptr) {
            printf("[ERROR] 创建输入 dataset 失败\n");
            ret = 1;
            break;
        }
        const std::string inPaths[2] = {xPath, yPath};
        for (size_t i = 0; i < numInputs; ++i) {
            const size_t modelSize = aclmdlGetInputSizeByIndex(desc, i);
            std::vector<char> hostBuf;
            if (!ReadFile(inPaths[i], hostBuf)) {
                ret = 1;
                break;
            }
            if (hostBuf.size() != modelSize) {
                printf("[ERROR] 输入 %zu 文件大小 %zu 字节，模型要求 %zu 字节（shape/dtype 不匹配？）\n",
                       i, hostBuf.size(), modelSize);
                ret = 1;
                break;
            }
            void *devPtr = nullptr;
            if (aclrtMalloc(&devPtr, modelSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                printf("[ERROR] 输入 %zu 申请 Device 内存失败\n", i);
                ret = 1;
                break;
            }
            inputDevPtrs.push_back(devPtr);
            if (aclrtMemcpy(devPtr, modelSize, hostBuf.data(), modelSize, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
                printf("[ERROR] 输入 %zu 拷贝到 Device 失败\n", i);
                ret = 1;
                break;
            }
            aclDataBuffer *dataBuf = aclCreateDataBuffer(devPtr, modelSize);
            if (dataBuf == nullptr || aclmdlAddDatasetBuffer(inputDataset, dataBuf) != ACL_SUCCESS) {
                printf("[ERROR] 输入 %zu 挂载到 dataset 失败\n", i);
                ret = 1;
                break;
            }
            dataBuffers.push_back(dataBuf);
        }
        if (ret != 0) {
            break;
        }

        // ---------------- 输出 ----------------
        outputDataset = aclmdlCreateDataset();
        if (outputDataset == nullptr) {
            printf("[ERROR] 创建输出 dataset 失败\n");
            ret = 1;
            break;
        }
        for (size_t i = 0; i < numOutputs; ++i) {
            const size_t modelSize = aclmdlGetOutputSizeByIndex(desc, i);
            void *devPtr = nullptr;
            if (aclrtMalloc(&devPtr, modelSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                printf("[ERROR] 输出 %zu 申请 Device 内存失败\n", i);
                ret = 1;
                break;
            }
            outputDevPtrs.push_back(devPtr);
            aclDataBuffer *dataBuf = aclCreateDataBuffer(devPtr, modelSize);
            if (dataBuf == nullptr || aclmdlAddDatasetBuffer(outputDataset, dataBuf) != ACL_SUCCESS) {
                printf("[ERROR] 输出 %zu 挂载到 dataset 失败\n", i);
                ret = 1;
                break;
            }
            dataBuffers.push_back(dataBuf);
        }
        if (ret != 0) {
            break;
        }

        // ---------------- 执行 ----------------
        if (aclmdlExecute(modelId, inputDataset, outputDataset) != ACL_SUCCESS) {
            printf("[ERROR] aclmdlExecute 执行失败\n");
            ret = 1;
            break;
        }
        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
            printf("[ERROR] aclrtSynchronizeStream 失败\n");
            ret = 1;
            break;
        }

        // ---------------- 回写结果 ----------------
        for (size_t i = 0; i < numOutputs; ++i) {
            const size_t modelSize = aclmdlGetOutputSizeByIndex(desc, i);
            std::vector<char> hostBuf(modelSize);
            if (aclrtMemcpy(hostBuf.data(), modelSize, outputDevPtrs[i], modelSize,
                            ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
                printf("[ERROR] 输出 %zu 拷贝回 Host 失败\n", i);
                ret = 1;
                break;
            }
            const std::string outPath = (numOutputs == 1) ? zPath : (zPath + "." + std::to_string(i));
            if (!WriteFile(outPath, hostBuf.data(), modelSize)) {
                ret = 1;
                break;
            }
            printf("[INFO] 输出 %zu 已写入 %s（%zu 字节）\n", i, outPath.c_str(), modelSize);
        }
    } while (false);

    // ---------------- 资源释放（逆序） ----------------
    if (inputDataset != nullptr) {
        aclmdlDestroyDataset(inputDataset);
    }
    if (outputDataset != nullptr) {
        aclmdlDestroyDataset(outputDataset);
    }
    // dataset 释放之后再销毁 dataBuffer，最后释放 Device 内存
    for (auto *buf : dataBuffers) {
        aclDestroyDataBuffer(buf);
    }
    for (auto *ptr : inputDevPtrs) {
        aclrtFree(ptr);
    }
    for (auto *ptr : outputDevPtrs) {
        aclrtFree(ptr);
    }
    if (desc != nullptr) {
        aclmdlDestroyDesc(desc);
    }
    if (modelLoaded) {
        aclmdlUnload(modelId);
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    if (deviceSet) {
        aclrtResetDevice(kDeviceId);
    }
    if (aclInited) {
        aclFinalize();
    }
    return ret;
}
