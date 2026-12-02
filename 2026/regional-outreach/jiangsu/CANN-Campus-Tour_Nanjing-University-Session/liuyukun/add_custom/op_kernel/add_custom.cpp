/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现：z = x + y（逐元素相加）
 *
 * x / y / z 均为 float16、ND 格式、2 维同 shape（如 [N2, N1]）。
 * 总数据量在 AI Core 之间均匀划分（含尾部处理），每个 Core 按
 * TILE_LEN 个元素分块处理：MTE2 GM->UB 搬入、Vector 相加、
 * MTE3 UB->GM 写回，各阶段之间用 PipeBarrier<PIPE_ALL> 做全流水
 * 同步，保证任意数据规模下的正确性。
 */
#include "kernel_operator.h"

#include "../op_host/add_custom_tiling.h"

namespace {
// 每次处理的元素个数（编译期常量，用于 UB 分配）
constexpr uint32_t TILE_LEN = 2048;
}

extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                                 __gm__ uint8_t *z, __gm__ uint8_t *workspace,
                                                 __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    // 注册 TilingData 结构体类型，并将 Tiling 参数反序列化为结构体实例
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);
    const uint32_t totalLength = tilingData.totalLength;

    // 计算本 AI Core 负责的数据范围：totalLength 在 blockNum 个 Core 间均分，
    // 前 remainder 个 Core 各多处理 1 个元素（尾部处理）
    const uint32_t blockNum = AscendC::GetBlockNum();
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    const uint32_t perBlock = totalLength / blockNum;
    const uint32_t remainder = totalLength % blockNum;
    const uint32_t blockLen = perBlock + (blockIdx < remainder ? 1 : 0);
    const uint32_t blockOffset = blockIdx * perBlock + (blockIdx < remainder ? blockIdx : remainder);

    // 将全局张量绑定到本 Core 的数据范围
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + blockOffset, blockLen);
    yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + blockOffset, blockLen);
    zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + blockOffset, blockLen);

    // 分配 UB 局部内存（x / y / z 各一组）
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
    AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, TILE_LEN>();
    AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, TILE_LEN>();
    AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, TILE_LEN>();

    // 分块处理；最后一块可能不足 TILE_LEN 个元素（尾部）
    for (uint32_t i = 0; i < blockLen; i += TILE_LEN) {
        const uint32_t curLen = (blockLen - i) < TILE_LEN ? (blockLen - i) : TILE_LEN;

        // 1) MTE2：全局内存 -> UB（搬入 x、y）
        AscendC::DataCopy(xLocal, xGm[i], curLen);
        AscendC::DataCopy(yLocal, yGm[i], curLen);
        AscendC::PipeBarrier<PIPE_ALL>();  // 等待搬入完成后 Vector 再读取

        // 2) Vector：在 UB 中计算 z = x + y
        AscendC::Add(zLocal, xLocal, yLocal, curLen);
        AscendC::PipeBarrier<PIPE_ALL>();  // 等待计算完成后 MTE3 再读取

        // 3) MTE3：UB -> 全局内存（写回 z）
        AscendC::DataCopy(zGm[i], zLocal, curLen);
        AscendC::PipeBarrier<PIPE_ALL>();  // 等待写回完成，UB 方可复用
    }

    AscendC::PipeBarrier<PIPE_ALL>();
}
