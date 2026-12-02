/**
 * @file inplace_rsqrt_kernel.cpp
 * @brief InplaceRsqrt 的 AscendC Kernel 实现（原位 1/sqrt(x)）。
 *
 * 输入语义：输入张量 self（LocalTensor<half> 语义，GM 上的 4 维 [N4, N3, N2, N1]
 *           float16 ND 张量）。
 * 输出语义：原位（in-place）—— 结果直接写回 self 对应的 GM 内存，
 *           框架下发的 out 与 self 为同一块内存（别名）。
 *
 * 计算链（全程向量指令，批量处理，无标量循环）：
 *   MTE2 搬运(GM->UB)
 *     -> UpConvert(half -> float32)
 *     -> Sqrt(float32 向量开方)
 *     -> Div(1.0f, ·)   // 取倒数，与 Sqrt 合起来即 vrsqrt 的等效向量实现
 *     -> DownConvert(float32 -> half)
 *   MTE3 写回(UB->GM，原位覆盖)
 *
 * 说明：kernel 内的 while 是【按块分批】的数据并行循环（每批 BLOCK_ELEM 个元素
 *       由向量指令一次完成），不是逐元素标量循环；这是 AscendC 处理任意大小
 *       张量的标准方式。
 *
 * 原位安全：读（inQue）与写（outQue）位于不同 UB 缓冲，整块读出、计算、
 *           整块写回，读写之间无别名冲突。
 */
#include "kernel_operator.h"

#include "inplace_rsqrt_tiling.h"

using namespace AscendC;

namespace {
/// 每批处理的元素数：8192 个 half = 16KB（适配 UB 数据区，且为向量倍数）
constexpr int32_t BLOCK_ELEM = 8192;
}  // namespace

/**
 * InplaceRsqrt 主计算逻辑。
 * @tparam T 输入/输出数据类型（本算子要求 T = half）
 * @param self 输入张量 GM 地址（本 Core 分片起始地址，由框架按 blockDim 切分下发）
 * @param out  输出张量 GM 地址（原位算子中与 self 为同一块内存）
 */
template <typename T>
__aicore__ inline void InplaceRsqrtKernel(GM_ADDR self, GM_ADDR out)
{
    // --- 取 Tiling 数据 ---
    inplace_rsqrt::InplaceRsqrtTilingData tiling;
    GetTilingData(tiling);

    // --- 初始化流水线与缓冲（CC 统一缓冲） ---
    TPipe pipe;
    TQue<QuePosition::CC, 1> inQue;    // 输入（T = half）
    TQue<QuePosition::CC, 1> calcQue;  // float32 中间量（UpConvert 结果 / 倒数结果）
    TQue<QuePosition::CC, 1> sqrtQue;  // float32 Sqrt 结果
    TQue<QuePosition::CC, 1> outQue;   // 输出（T = half）
    inQue.InitBuffer(pipe, BLOCK_ELEM * static_cast<int32_t>(sizeof(T)));
    calcQue.InitBuffer(pipe, BLOCK_ELEM * static_cast<int32_t>(sizeof(float)));
    sqrtQue.InitBuffer(pipe, BLOCK_ELEM * static_cast<int32_t>(sizeof(float)));
    outQue.InitBuffer(pipe, BLOCK_ELEM * static_cast<int32_t>(sizeof(T)));

    int64_t remain = static_cast<int64_t>(tiling.blockLen);  // 本 Core 待处理元素数
    int64_t offset = 0;                                      // GM 字节偏移

    // --- 按块分批处理（数据并行，批内全部为向量指令） ---
    while (remain > 0) {
        int32_t cur = (remain > BLOCK_ELEM) ? BLOCK_ELEM : static_cast<int32_t>(remain);
        int32_t curBytes = cur * static_cast<int32_t>(sizeof(T));

        // 1) MTE2：GM -> UB（读入本批）
        inQue.DataCopy(self + offset, curBytes);

        // 2) half -> float32（向量转换）
        UpConvert(calcQue, inQue, cur);

        // 3) 向量开方：sqrtQue = sqrt(calcQue)
        Sqrt(sqrtQue, calcQue, cur);

        // 4) 向量取倒数：calcQue = 1.0f / sqrtQue  —— 与上步合成 1/sqrt(x)
        Div(calcQue, 1.0f, sqrtQue, cur);

        // 5) float32 -> half（向量转换）
        DownConvert(outQue, calcQue, cur);

        // 6) MTE3：UB -> GM（原位写回）
        outQue.DataCopy(out + offset, curBytes);

        // 等待本批搬运完成，释放缓冲供下一批复用
        pipe.WaitForEmpty(inQue);
        pipe.WaitForEmpty(outQue);

        offset += curBytes;
        remain -= cur;
    }
}

/**
 * Kernel 入口（extern "C" 导出，框架按名调用）。
 * 本算子数据类型固定为 float16（half），在此实例化。
 */
extern "C" __global__ __aicore__ void inplace_rsqrt(GM_ADDR self, GM_ADDR out)
{
    InplaceRsqrtKernel<half>(self, out);
}
