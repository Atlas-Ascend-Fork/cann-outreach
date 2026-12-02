/**
 * @file add_custom.cpp
 * @brief add_custom 算子 kernel 侧实现：z = x + y（逐元素加法）
 *
 * 输入 x, y：float16，ND 格式，2 维 shape [N2, N1]（实现按元素个数处理，亦兼容任意维数）
 * 输出 z：   float16，ND 格式
 *
 * 实现思路：将张量视为 totalLength 个 fp16 元素的连续序列，
 * 按 BLOCK_DIM 个 AI Core 均分（最后一核处理余数）；
 * 每核按块循环执行“MTE2 搬入 -> Vector Add -> MTE2 搬出”，双缓冲流水。
 */
#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

namespace {
// 单块最大 float16 元素个数：8192 x 2B = 16KB。
// x/y/z 三个队列各双缓冲，UB 占用 3 x 16KB x 2 = 96KB < 192KB（910B 单核 UB 上限）
constexpr uint32_t MAX_TILE_LEN = 8192;
}

// 一块数据的逐元素加法
__aicore__ inline void AddCompute(TQue<QuePos::LCM, 1> &xIn, TQue<QuePos::LCM, 1> &yIn,
                                  TQue<QuePos::LCM, 1> &zOut, const int32_t tileLen)
{
    const LocalTensor<float16> xLocal = xIn.AllocTensor<float16>(tileLen);
    const LocalTensor<float16> yLocal = yIn.AllocTensor<float16>(tileLen);
    const LocalTensor<float16> zLocal = zOut.AllocTensor<float16>(tileLen);
    AscendC::Add(zLocal, xLocal, yLocal);
    xIn.FreeTensor(xLocal);
    yIn.FreeTensor(yLocal);
    zOut.FreeTensor(zLocal);
}

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(TilingData);
    GET_TILING_DATA(tilingData, tiling);
    const uint32_t totalLength = tilingData.totalLength;
    if (totalLength == 0) {
        return;
    }

    // 多核数据切分：每核处理 ceil(totalLength / coreNum) 个连续元素，最后一核处理余数
    const uint32_t coreNum = static_cast<uint32_t>(GetCoreNum());
    const uint32_t coreLen = (totalLength + coreNum - 1) / coreNum;
    const uint32_t offset = static_cast<uint32_t>(GetBlockIdx()) * coreLen;
    // 空核保护：小块 + 多核时，某核的 offset 可能已到达/超过数据末尾。
    // 此时必须把 remain 置 0 跳过本核；否则 totalLength - offset 会 uint32 无符号下溢，
    // remain 变成接近 2^32 的大数，触发越界 DataCopy。
    uint32_t remain = 0;
    if (offset < totalLength) {
        remain = coreLen;
        if (offset + remain > totalLength) {
            remain = totalLength - offset;  // offset < totalLength，此处不会下溢
        }
    }

    // 本核数据再切分为 tileNum 块，单块大小受 MAX_TILE_LEN 限制以保证放入 UB
    uint32_t tileLen = (coreLen + tilingData.tileNum - 1) / tilingData.tileNum;
    if (tileLen > MAX_TILE_LEN) {
        tileLen = MAX_TILE_LEN;
    }

    TPipe pipe;
    pipe.InitPipe<MAX_TILE_LEN, 2, MAX_TILE_LEN, 2, MAX_TILE_LEN, 2>();
    TQue<QuePos::LCM, 1> xIn;
    TQue<QuePos::LCM, 1> yIn;
    TQue<QuePos::LCM, 1> zOut;
    InitQue(pipe, xIn, yIn, zOut);

    uint32_t gmOffset = offset;
    while (remain > 0) {
        uint32_t curLen = tileLen;
        if (curLen > remain) {
            curLen = remain;
        }
        DataCopy(xIn.GetTensor(), x + gmOffset * sizeof(float16), curLen);
        DataCopy(yIn.GetTensor(), y + gmOffset * sizeof(float16), curLen);
        AddCompute(xIn, yIn, zOut, static_cast<int32_t>(curLen));
        DataCopy(z + gmOffset * sizeof(float16), zOut.GetTensor(), curLen);
        gmOffset += curLen;
        remain -= curLen;
    }
    pipe.Wait();
}
