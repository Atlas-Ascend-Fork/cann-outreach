/**
 * @file    add_custom.cpp
 * @brief   AddCustom 算子 Host 侧实现：tiling 数据结构注册与 tiling 策略计算
 *
 *          算子功能：z = x + y（逐元素加法），float16，ND，2 维 shape [N2, N1]
 *
 *          Tiling 策略：
 *          1. 读取硬件平台信息（AIV 核数、单核 UB 容量）；
 *          2. 由输入 x 的 shape 计算元素总数 totalLength = N2 * N1；
 *          3. 以 32 字节（16 个 float16 元素）为对齐粒度计算使用的核数 useCoreNum，
 *             保证每核至少分到一个对齐数据块，除不尽的余量由最后一核统一处理
 *             （余量划分逻辑见 Kernel 侧实现）；
 *          4. 依据 UB 容量计算单次迭代处理长度 tileLength（x、y、z 三组双缓冲，
 *             并预留 20% UB 运行开销）；
 *          5. 将 totalLength、tileLength 写入 AddCustomTilingData 下发给 Kernel，
 *             并通过 SetBlockDim 设置实际启动核数。
 *
 *          本文件编译为 libcust_op_master.so，安装至算子包 framework/ 目录。
 */
#include "register.h"
#include "tiling/platform/platform_ascendc.h"

#include "add_custom_tiling.h"

namespace optiling {

namespace {
constexpr uint32_t BLOCK_SIZE = 32;      // 数据 32 字节对齐约束
constexpr uint32_t HALF_SIZE = 2;        // float16 占 2 字节
constexpr uint32_t BUFFER_NUM = 2;       // UB 双缓冲
constexpr uint32_t UB_QUEUE_NUM = 3;     // x、y、z 共三组 UB 队列缓冲
constexpr uint32_t UB_USABLE_PERCENT = 80;  // UB 实际可用比例（预留 20% 运行开销）

// 将 length 向下对齐到 alignSize 的整数倍
inline uint32_t AlignDown(uint32_t length, uint32_t alignSize)
{
    return length / alignSize * alignSize;
}
}  // namespace

// 注册 AddCustom 算子的 tiling 数据结构
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData);

// 注册 AddCustom 算子的 tiling 计算函数
REGISTER_TILING_FUNC(AddCustom)
{
    // 1. 获取硬件平台信息
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();    // 可用 AIV 核数
    uint32_t ubSizeKB = ascendcPlatform.GetCoreMemAiv();  // 单核 UB 容量，单位 KB

    // 2. 由输入 x 的 shape 计算元素总数（shape 为 2 维 [N2, N1]，即 N2 * N1）
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return 0;
    }
    int64_t totalLength = 0;
    auto xShape = inputDesc->GetShape();
    for (auto dim : xShape) {
        totalLength = (totalLength == 0) ? dim : totalLength * dim;
    }

    // 3. 对齐粒度：float16 占 2 字节，16 个元素即 32 字节
    uint32_t alignSize = BLOCK_SIZE / HALF_SIZE;  // 16
    uint32_t blockCount = static_cast<uint32_t>(totalLength) / alignSize;  // 对齐数据块个数

    // 4. 计算使用的核数：不超过硬件核数，且每核至少处理一个对齐数据块
    uint32_t useCoreNum = (aivNum < blockCount) ? aivNum : blockCount;
    if (useCoreNum == 0) {
        useCoreNum = 1;
    }

    // 5. 每核基础数据长度（不含余量，余量由最后一核统一处理，见 Kernel 侧）
    uint32_t baseLength = AlignDown(static_cast<uint32_t>(totalLength) / useCoreNum, alignSize);
    if (baseLength < alignSize) {
        baseLength = alignSize;
    }

    // 6. 计算 tileLength：UB 需同时容纳 x、y、z 三组双缓冲，并预留 20% 运行开销
    uint32_t usableUbBytes = ubSizeKB * 1024 * UB_USABLE_PERCENT / 100;
    uint32_t maxTileLength = AlignDown(usableUbBytes / (UB_QUEUE_NUM * BUFFER_NUM * HALF_SIZE), alignSize);
    uint32_t tileLength = (baseLength < maxTileLength) ? AlignDown(baseLength, alignSize) : maxTileLength;
    if (tileLength < alignSize) {
        tileLength = alignSize;
    }

    // 7. 写入 tiling 数据，下发给 Kernel
    SET_TILING_KEY(0);
    auto* tiling = reinterpret_cast<AddCustomTilingData*>(context->GetRawTilingData());
    tiling->totalLength.SetValue(static_cast<uint32_t>(totalLength));
    tiling->tileLength.SetValue(tileLength);

    // 8. 设置实际启动核数（Kernel 侧 GetBlockNum() 读取该值）
    context->SetBlockDim(useCoreNum);

    return tiling->GetDataSize();
}

}  // namespace optiling
