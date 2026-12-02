/**
 * @file relu.cpp
 * @brief Relu 算子 Kernel 侧实现（Ascend C）
 *
 * 计算公式：y = max(x, 0)
 * 输入输出：各 1 个，float16，ND；shape 为 4 维，如 [N4, N3, N2, N1]。
 *
 * 数据处理方式：
 *   1) 4 维 shape 在 Host 侧按 ND 连续展平成一维，Kernel 侧只按一维连续区间处理，
 *      不做 stride / 非连续搬运。
 *   2) 分核：第 i 个核负责区间
 *          [i * blockLength, min((i + 1) * blockLength, totalLength))
 *      blockLength 是 Host 侧向上取整得到的每核长度，除最后一个核外每核都是 blockLength 个元素，
 *      最后一个核只处理 totalLength 的余量，保证既没有空核、也不会重复计算。
 *   3) 分块：每核内部再切成 tileLength 大小的块，最后一块可能不足 tileLength（尾块）。
 *   4) 搬运：统一使用 DataCopyPad。
 *      原因：核间起始偏移（i * blockLength）与尾块长度都不保证 32B 对齐，普通 DataCopy
 *      要求搬运长度、地址均按 32B 对齐，否则会读到/写到有效数据之外。
 *      DataCopyPad 按"实际字节数"搬运，尾块只搬 count * 2 字节，天然不越界；
 *      同时严格禁止"把 totalLength 向上对齐后整块搬运"的写法。
 */
#include "kernel_operator.h"
#include "../op_host/relu_tiling.h"

using namespace AscendC;

// Double Buffer 深度：与 Host 侧 RELU_BUFFER_NUM 保持一致
constexpr int32_t BUFFER_NUM = static_cast<int32_t>(RELU_BUFFER_NUM);

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    /**
     * @brief 初始化：切分本核负责的区间，并按 tileLength 申请 UB 上的 Double Buffer
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData& tilingData)
    {
        this->totalLength = tilingData.totalLength;
        this->blockLength = tilingData.blockLength;
        this->tileLength = tilingData.tileLength;

        uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
        uint64_t coreOffset = static_cast<uint64_t>(coreIdx) * static_cast<uint64_t>(this->blockLength);

        // 防御：Host 侧已保证 blockDim * blockLength >= totalLength 且无空核，
        // 这里再做一次边界判断，保证即使参数异常也不会越界访问。
        if (coreOffset >= static_cast<uint64_t>(this->totalLength)) {
            this->coreLength = 0;
            return;
        }

        uint64_t remain = static_cast<uint64_t>(this->totalLength) - coreOffset;
        this->coreLength = static_cast<uint32_t>(remain > this->blockLength ? this->blockLength : remain);

        // 本核视角的 GM 视图：起始地址偏移 + 本核长度
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x) + coreOffset, this->coreLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y) + coreOffset, this->coreLength);

        // UB 分配：输入 / 输出各 BUFFER_NUM 块，每块 tileLength 个 float16
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    /**
     * @brief 主流程：按 tile 循环执行 CopyIn -> Compute -> CopyOut
     */
    __aicore__ inline void Process()
    {
        if (this->coreLength == 0) {
            return;
        }

        // 本核实际 tile 数 = ceil(coreLength / tileLength)，不超过 Host 给出的 tileNum
        uint32_t loopCount = (this->coreLength + this->tileLength - 1) / this->tileLength;
        for (uint32_t i = 0; i < loopCount; ++i) {
            uint32_t offset = i * this->tileLength;
            // 最后一块（尾块）只取剩余元素，绝不超过 coreLength
            uint32_t count = this->coreLength - offset;
            if (count > this->tileLength) {
                count = this->tileLength;
            }
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    /**
     * @brief GM -> UB：按实际字节数搬运，尾块不补齐、不越界
     */
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();

        DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * sizeof(half)), 0, 0, 0);
        DataCopyPadExtParams<half> padParams(false, 0, 0, static_cast<half>(0));
        DataCopyPad(xLocal, xGm[offset], copyParams, padParams);

        inQueueX.EnQue(xLocal);
    }

    /**
     * @brief 向量计算：y = max(x, 0)，只计算本块真实有效的 count 个元素
     */
    __aicore__ inline void Compute(uint32_t count)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();

        // Relu 向量指令（等价于 Maxs(x, 0)），支持 float16
        Relu(yLocal, xLocal, static_cast<int32_t>(count));

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    /**
     * @brief UB -> GM：同样按实际字节数写回，尾块不写脏数据、不越界
     */
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();

        DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * sizeof(half)), 0, 0, 0);
        DataCopyPad(yGm[offset], yLocal, copyParams);

        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;    // 输入队列（GM -> UB）
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;  // 输出队列（UB -> GM）
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    uint32_t totalLength = 0;  // 展平后的总元素数
    uint32_t blockLength = 0;  // 每核长度（向上取整）
    uint32_t tileLength = 0;   // 单块长度
    uint32_t coreLength = 0;   // 本核实际处理的元素数
};

/**
 * @brief Relu 算子 Kernel 入口
 * @note  函数名（relu）必须与算子原型（Relu）的小写形式一致，框架据此匹配内核
 */
extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReluTilingData);
    GET_TILING_DATA(tilingData, tiling);

    (void)workspace;  // 本算子不需要 workspace

    KernelRelu op;
    op.Init(x, y, tilingData);
    op.Process();
}
