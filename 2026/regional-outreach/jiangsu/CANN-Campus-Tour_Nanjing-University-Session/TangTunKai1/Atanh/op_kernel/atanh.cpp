/**
 * @file atanh.cpp
 * @brief atanh 算子核函数（Kernel）侧实现
 *
 * 计算功能: y = atanh(x)，逐元素反双曲正切，x/y 均为 float16、ND 格式。
 *
 * 实现要点:
 *  - TPipe/TQue 双缓冲（inQueueX/outQueueY 各 2 块），MTE2 搬入与 MTE3 搬出
 *    同 Vector 计算并行，掩盖数据搬运延迟；
 *  - 计算核心调用 AscendC::Atanh 高阶接口，该接口内部实现需要临时空间，
 *    临时空间在 tmpQue（VECCALC）队列中分配，大小由 Host 侧 Tiling 计算
 *    （GetAtanhMaxMinTmpSize）后通过 tmpBufferSize 传入；
 *  - 尾块处理: 每个核的最后一块数据长度为 16 元素（32B）对齐，
 *    可直接用 DataCopy 连续搬运，不会丢失元素或越界访问。
 */
#include "kernel_operator.h"

#include "atanh_tiling.h"

namespace atanhkernel {

constexpr int32_t BUFFER_NUM = 2; // 双缓冲：MTE 搬运与 Vector 计算重叠

/**
 * @brief atanh 算子核函数实现类
 */
class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    /**
     * @brief 初始化 GM 张量、核内切分参数与 UB 缓冲
     *
     * @param x 输入张量 GM 地址（float16, ND）
     * @param y 输出张量 GM 地址（float16, ND）
     * @param tilingData Host 侧计算的 Tiling 参数
     */
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, const AtanhTilingData &tilingData)
    {
        ascendc_assert(tilingData.coreNum != 0, "coreNum can not be zero.\n");
        ascendc_assert(tilingData.tileLength != 0, "tileLength can not be zero.\n");

        this->coreIdx = AscendC::GetBlockIdx();
        this->isLastCore = (this->coreIdx == tilingData.coreNum - 1);
        // 本核数据长度与 GM 偏移（均为 16 元素对齐）
        this->coreLen = tilingData.blockLength + (this->isLastCore ? tilingData.lastCoreExtraLen : 0);
        this->coreOffset = this->coreIdx * tilingData.blockLength;

        this->xGm.SetGlobalBuffer((__gm__ half *)(x) + this->coreOffset, this->coreLen);
        this->yGm.SetGlobalBuffer((__gm__ half *)(y) + this->coreOffset, this->coreLen);

        // 本核主块个数与尾块长度（尾块长度 = coreLen % tileLength，为 0 或 16 元素对齐）
        this->tileLength = tilingData.tileLength;
        this->tileNum = this->coreLen / this->tileLength;
        this->lastTileLength = this->coreLen - this->tileNum * this->tileLength;

        // UB 空间: 输入/输出双缓冲 + Atanh 临时空间
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(tmpQue, 1, tilingData.tmpBufferSize);
    }

    /**
     * @brief 主处理流程: 循环处理主块，随后处理尾块
     */
    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->tileNum; ++i) {
            uint32_t offset = i * this->tileLength;
            CopyIn(offset, this->tileLength);
            Compute(this->tileLength);
            CopyOut(offset, this->tileLength);
        }
        if (this->lastTileLength > 0) {
            uint32_t offset = this->tileNum * this->tileLength;
            CopyIn(offset, this->lastTileLength);
            Compute(this->lastTileLength);
            CopyOut(offset, this->lastTileLength);
        }
    }

private:
    /**
     * @brief MTE2: 将本核内 offset 处的 tile 数据从 GM 搬运至 UB
     */
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::DataCopy(xLocal, xGm[offset], len);
        inQueueX.EnQue(xLocal);
    }

    /**
     * @brief Vector 计算: y = atanh(x)，Atanh 内部使用 tmpQue 中的临时空间
     */
    __aicore__ inline void Compute(uint32_t len)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        AscendC::LocalTensor<uint8_t> tmpLocal = tmpQue.AllocTensor<uint8_t>();
        AscendC::Atanh(yLocal, xLocal, tmpLocal, len);
        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
        tmpQue.FreeTensor(tmpLocal);
    }

    /**
     * @brief MTE3: 将计算结果从 UB 搬运至 GM
     */
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        AscendC::LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        AscendC::DataCopy(yGm[offset], yLocal, len);
        outQueueY.FreeTensor(yLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueX;   ///< 输入队列（双缓冲）
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueueY; ///< 输出队列（双缓冲）
    AscendC::TQue<AscendC::TPosition::VECCALC, 1> tmpQue;   ///< Atanh 临时空间队列
    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> yGm;
    uint32_t coreIdx = 0;
    bool isLastCore = false;
    uint32_t coreLen = 0;
    uint32_t coreOffset = 0;
    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
    uint32_t lastTileLength = 0;
};

} // namespace atanhkernel

/**
 * @brief atanh 算子核函数入口
 *
 * @param x 输入张量 GM 地址（float16, ND）
 * @param y 输出张量 GM 地址（float16, ND）
 * @param workspace 算子 workspace 地址（本算子未使用）
 * @param tiling TilingData 数据地址
 */
extern "C" __global__ __aicore__ void atanh(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *workspace,
                                            __gm__ uint8_t *tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AtanhTilingData); // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);      // 反序列化 tiling 参数至结构体实例

    atanhkernel::KernelAtanh op;
    op.Init(x, y, tilingData);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
