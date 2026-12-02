/**
 * @file    add_custom.cpp
 * @brief   AddCustom 算子 Kernel 侧实现（Ascend C 编程语言）
 *
 *          功能：对两个输入张量 x、y 执行逐元素加法，z = x + y
 *          数据类型：float16；Shape：2 维 [N2, N1]；数据格式：ND
 *
 *          执行流程（每次迭代三级流水）：
 *            CopyIn  : GM -> UB（DataCopy 将 x、y 搬入片上缓存）
 *            Compute : Vector 单元执行 Add 指令完成逐元素加法
 *            CopyOut : UB -> GM（DataCopy 将结果 z 写回全局内存）
 *
 *          多核切分：Host 侧 tiling 下发 totalLength（元素总数）与
 *          tileLength（单次迭代处理长度）；各 AI Core 均分数据（按 32 字节
 *          对齐取整），除不尽的余量统一交给最后一核处理。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

namespace {
constexpr uint32_t BUFFER_NUM = 2;   // UB 缓冲深度（双缓冲）
constexpr uint32_t BLOCK_SIZE = 32;  // 数据需 32 字节对齐

// 将 length 向下对齐到 alignSize 的整数倍
__aicore__ inline uint32_t AlignDown(uint32_t length, uint32_t alignSize)
{
    return length / alignSize * alignSize;
}
}  // namespace

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    /**
     * @brief 初始化：解析 tiling、计算本核数据范围、申请 UB 缓冲
     * @param x       输入张量 x 的 GM 地址
     * @param y       输入张量 y 的 GM 地址
     * @param z       输出张量 z 的 GM 地址
     * @param tiling  tiling 数据的 GM 地址
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
    {
        // 1. 读取 Host 侧下发的 tiling 数据
        GET_TILING_DATA_WITH_STRUCT(AddCustomTilingData, tilingData, tiling);
        totalLength = tilingData.totalLength;
        tileLength = tilingData.tileLength;

        // 2. 计算本 AI Core 负责的数据长度与 GM 起始偏移
        //    切分策略：各核均分数据并按 32 字节对齐取整，除不尽的余量由最后一核处理
        uint32_t blockNum = GetBlockNum();
        uint32_t alignSize = BLOCK_SIZE / sizeof(half);  // float16 占 2 字节，16 个元素 = 32 字节
        uint32_t baseLength = AlignDown(totalLength / blockNum, alignSize);
        uint32_t offset = baseLength * GetBlockIdx();
        blockLength = (GetBlockIdx() == blockNum - 1) ? (totalLength - offset) : baseLength;

        // 3. 迭代次数 = ceil(blockLength / tileLength)
        loopCount = (blockLength + tileLength - 1) / tileLength;

        // 4. 设置本核的 GM 张量视图
        xGm.SetGlobalBuffer((__gm__ half*)x + offset, blockLength);
        yGm.SetGlobalBuffer((__gm__ half*)y + offset, blockLength);
        zGm.SetGlobalBuffer((__gm__ half*)z + offset, blockLength);

        // 5. 初始化 UB 缓冲：x、y、z 三个队列，各 BUFFER_NUM 块 tileLength 大小的缓冲
        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    /**
     * @brief 主流程：迭代执行 CopyIn -> Compute -> CopyOut 三级流水
     */
    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 计算第 progress 次迭代实际处理的元素个数（尾块按剩余长度处理）
    __aicore__ inline uint32_t GetCalLength(uint32_t progress) const
    {
        uint32_t remain = blockLength - progress * tileLength;
        return (remain > tileLength) ? tileLength : remain;
    }

    // CopyIn：将第 progress 块 x、y 数据从 GM 搬入 UB
    __aicore__ inline void CopyIn(uint32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        uint32_t calLength = GetCalLength(progress);
        DataCopy(xLocal, xGm[progress * tileLength], calLength);
        DataCopy(yLocal, yGm[progress * tileLength], calLength);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // Compute：Vector 单元执行逐元素加法 z = x + y
    __aicore__ inline void Compute(uint32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        uint32_t calLength = GetCalLength(progress);
        Add(zLocal, xLocal, yLocal, calLength);
        outQueueZ.EnQue(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // CopyOut：将第 progress 块计算结果从 UB 写回 GM
    __aicore__ inline void CopyOut(uint32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        uint32_t calLength = GetCalLength(progress);
        DataCopy(zGm[progress * tileLength], zLocal, calLength);
        outQueueZ.FreeTensor(zLocal);
    }

    TPipe pipe;                                               // UB 资源管理
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;  // 输入队列（x、y）
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;          // 输出队列（z）
    GlobalTensor<half> xGm, yGm, zGm;                         // 本核的 GM 张量视图
    uint32_t totalLength = 0;  // 元素总个数
    uint32_t blockLength = 0;  // 本核负责的元素个数
    uint32_t tileLength = 0;   // 单次迭代处理的元素个数
    uint32_t loopCount = 0;    // 迭代次数
};

/**
 * @brief Kernel 入口函数（由 CANN 算子框架调度执行）
 * @param x          输入张量 x 的 GM 地址
 * @param y          输入张量 y 的 GM 地址
 * @param z          输出张量 z 的 GM 地址
 * @param workspace  工作空间 GM 地址（本算子未使用）
 * @param tiling     tiling 数据的 GM 地址
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;  // 本算子无需 workspace
    KernelAddCustom addCustom;
    addCustom.Init(x, y, z, tiling);
    addCustom.Process();
}

#ifdef ASCENDC_CPU_DEBUG
// =============================================================================
// CPU 调试模式入口（Ascend C 直调模式，编译时定义 -DASCENDC_CPU_DEBUG）
//
// 编译方式: bash build.sh cpu     （产物: build_cpu/add_custom_cpu）
// 使用方式: ./add_custom_cpu <x.bin> <y.bin> <z_out.bin> [z_golden.bin]
//   x.bin / y.bin    float16 二进制输入（等长）
//   z_out.bin        算子计算结果输出文件
//   z_golden.bin     可选，黄金结果文件，提供时自动比对并打印 PASS/FAIL
// =============================================================================
#include <cstdio>
#include <fstream>
#include <vector>

namespace {
// 读取 float16 二进制文件
bool ReadBinFile(const char* path, std::vector<half>& data)
{
    std::ifstream fin(path, std::ios::binary | std::ios::ate);
    if (!fin.is_open()) {
        printf("[ERROR] 无法打开文件: %s\n", path);
        return false;
    }
    auto fileSize = static_cast<size_t>(fin.tellg());
    fin.seekg(0, std::ios::beg);
    if (fileSize == 0 || fileSize % sizeof(half) != 0) {
        printf("[ERROR] 文件 %s 长度非法（应为 float16 的整数倍且非空）\n", path);
        return false;
    }
    data.resize(fileSize / sizeof(half));
    fin.read(reinterpret_cast<char*>(data.data()), fileSize);
    return true;
}

// 写出 float16 二进制文件
bool WriteBinFile(const char* path, const std::vector<half>& data)
{
    std::ofstream fout(path, std::ios::binary);
    if (!fout.is_open()) {
        printf("[ERROR] 无法创建文件: %s\n", path);
        return false;
    }
    fout.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(half));
    return fout.good();
}
}  // namespace

int main(int argc, char* argv[])
{
    if (argc < 4) {
        printf("Usage: %s <x.bin> <y.bin> <z_out.bin> [z_golden.bin]\n", argv[0]);
        return -1;
    }

    std::vector<half> x;
    std::vector<half> y;
    if (!ReadBinFile(argv[1], x) || !ReadBinFile(argv[2], y)) {
        return -1;
    }
    if (x.empty() || x.size() != y.size()) {
        printf("[ERROR] 输入 x、y 长度必须一致且非空\n");
        return -1;
    }
    uint32_t length = static_cast<uint32_t>(x.size());
    std::vector<half> z(length, half(0.0f));

    // 构造 tiling 数据（字段顺序必须与 AddCustomTilingData 定义一致）
    uint32_t tileLength = 256;
    if (length < tileLength) {
        tileLength = (length / 16) * 16;
        if (tileLength == 0) {
            tileLength = 16;
        }
    }
    uint32_t tilingRaw[2] = {length, tileLength};

    // 调用 Kernel 入口（CPU 调试模式下 GM_ADDR 即普通内存指针，单核模拟执行）
    add_custom(x.data(), y.data(), z.data(), nullptr, tilingRaw);

    if (!WriteBinFile(argv[3], z)) {
        return -1;
    }
    printf("算子执行完成，结果已写入: %s（元素个数: %u）\n", argv[3], length);

    // 与黄金结果比对（可选）
    if (argc >= 5) {
        std::vector<half> zGolden;
        if (!ReadBinFile(argv[4], zGolden)) {
            return -1;
        }
        if (zGolden.size() != length) {
            printf("[ERROR] 黄金结果与输出长度不一致\n");
            return -1;
        }
        uint32_t errCount = 0;
        for (uint32_t i = 0; i < length; i++) {
            if (static_cast<float>(z[i]) != static_cast<float>(zGolden[i])) {
                if (errCount < 10) {
                    printf("[DIFF] index=%u, actual=%f, golden=%f\n", i,
                           static_cast<float>(z[i]), static_cast<float>(zGolden[i]));
                }
                errCount++;
            }
        }
        if (errCount == 0) {
            printf("[PASS] add_custom CPU 调试模式验证通过，%u 个元素全部一致\n", length);
            return 0;
        }
        printf("[FAIL] %u / %u 个元素不一致\n", errCount, length);
        return 1;
    }
    return 0;
}
#endif  // ASCENDC_CPU_DEBUG
