#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2;

/**
 * Gcd123 算子 Kernel 侧实现（AscendC）
 * 功能：对 self 与 other 逐元素求最大公约数（GCD）
 * 数据类型：float16；数据格式：ND；Shape：4 维 [N4, N3, N2, N1]
 * self 与 other 满足 Broadcast 关系，out 为 Broadcast 后的 shape
 *
 * float16 无法直接做取模运算，Kernel 内部将数值转回 int32 进行
 * 辗转相除（欧几里得算法）求 GCD，再转回 float16 输出。
 */
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    uint32_t totalNum = tilingData.totalNum;    // broadcast 后输出元素总数
    uint32_t selfNum = tilingData.selfNum;      // self 元素总数
    uint32_t otherNum = tilingData.otherNum;    // other 元素总数
    uint32_t dimNum = tilingData.dimNum;        // 4

    // 计算各维度 stride（以元素个数计）
    uint32_t outStr[4], selfStr[4], otherStr[4];
    outStr[3] = 1; selfStr[3] = 1; otherStr[3] = 1;
    for (int32_t i = 2; i >= 0; i--) {
        outStr[i] = outStr[i + 1] * tilingData.outShape[i + 1];
        selfStr[i] = tilingData.selfShape[i + 1] == 1 ? 0 : selfStr[i + 1] * tilingData.selfShape[i + 1];
        otherStr[i] = tilingData.otherShape[i + 1] == 1 ? 0 : otherStr[i + 1] * tilingData.otherShape[i + 1];
    }
    // self/other 某维为 1 时该维 stride 置 0（broadcast）
    for (int32_t i = 0; i < 4; i++) {
        if (tilingData.selfShape[i] == 1) {
            selfStr[i] = 0;
        }
        if (tilingData.otherShape[i] == 1) {
            otherStr[i] = 0;
        }
    }

    // 逐元素辗转相除法求最大公约数
    auto gcdPair = [](int32_t a, int32_t b) -> int32_t {
        if (a < 0) a = -a;
        if (b < 0) b = -b;
        while (b != 0) {
            int32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    };

    AscendC::TPipe pipe;
    // 每个 block 一次处理一个元素（元素级循环），buffer 按 tile 组织
    constexpr uint32_t TILE_LEN = 1024;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> otherBuf;
    pipe.InitBuffer(selfBuf, BUFFER_NUM * TILE_LEN * sizeof(half));
    pipe.InitBuffer(otherBuf, BUFFER_NUM * TILE_LEN * sizeof(half));

    AscendC::LocalTensor<half> selfLocal = selfBuf.Get<half>();
    AscendC::LocalTensor<half> otherLocal = otherBuf.Get<half>();

    uint32_t tileNum = (totalNum + TILE_LEN - 1) / TILE_LEN;
    for (uint32_t tileIdx = 0; tileIdx < tileNum; tileIdx++) {
        uint32_t tileStart = tileIdx * TILE_LEN;
        uint32_t tileElem = (tileStart + TILE_LEN <= totalNum) ? TILE_LEN : (totalNum - tileStart);
        uint32_t tileByte = tileElem * sizeof(half);

        // -------- self 分支 --------
        AscendC::GlobalTensor<half> selfGm;
        selfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self));
        if (selfNum == 1) {
            // self 全广播：只取第一个元素并复制到整个 tile
            selfLocal.SetValue(0, selfGm.GetValue(0));
            for (uint32_t i = 1; i < tileElem; i++) {
                selfLocal.SetValue(i, selfLocal.GetValue(0));
            }
        } else {
            // 逐元素按 broadcast 索引取值
            for (uint32_t i = 0; i < tileElem; i++) {
                uint32_t outIdx = tileStart + i;
                uint32_t idx[4];
                idx[0] = outIdx / outStr[0];
                idx[1] = (outIdx % outStr[0]) / outStr[1];
                idx[2] = (outIdx % outStr[1]) / outStr[2];
                idx[3] = outIdx % outStr[2];
                uint32_t selfIdx = idx[0] * selfStr[0] + idx[1] * selfStr[1]
                                 + idx[2] * selfStr[2] + idx[3] * selfStr[3];
                selfLocal.SetValue(i, selfGm.GetValue(selfIdx));
            }
        }

        // -------- other 分支 --------
        AscendC::GlobalTensor<half> otherGm;
        otherGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(other));
        if (otherNum == 1) {
            otherLocal.SetValue(0, otherGm.GetValue(0));
            for (uint32_t i = 1; i < tileElem; i++) {
                otherLocal.SetValue(i, otherLocal.GetValue(0));
            }
        } else {
            for (uint32_t i = 0; i < tileElem; i++) {
                uint32_t outIdx = tileStart + i;
                uint32_t idx[4];
                idx[0] = outIdx / outStr[0];
                idx[1] = (outIdx % outStr[0]) / outStr[1];
                idx[2] = (outIdx % outStr[1]) / outStr[2];
                idx[3] = outIdx % outStr[2];
                uint32_t otherIdx = idx[0] * otherStr[0] + idx[1] * otherStr[1]
                                  + idx[2] * otherStr[2] + idx[3] * otherStr[3];
                otherLocal.SetValue(i, otherGm.GetValue(otherIdx));
            }
        }

        // -------- 计算并写出 GCD --------
        AscendC::GlobalTensor<half> outGm;
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), totalNum);
        for (uint32_t i = 0; i < tileElem; i++) {
            int32_t a = static_cast<int32_t>(selfLocal.GetValue(i));
            int32_t b = static_cast<int32_t>(otherLocal.GetValue(i));
            int32_t g = gcdPair(a, b);
            outGm.SetValue(tileStart + i, static_cast<half>(g));
        }
    }
    pipe.Destroy();
}
