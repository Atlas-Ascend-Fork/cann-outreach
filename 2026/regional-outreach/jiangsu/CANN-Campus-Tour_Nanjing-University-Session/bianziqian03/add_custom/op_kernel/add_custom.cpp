/*
 * add_custom 算子 Kernel 侧实现（Device 侧）。
 *
 * 计算流程：z = x + y，逐元素 float16 加法。
 * 数据搬运采用 Double Buffer（BUFFER_NUM = 2）流水：
 *   CopyIn -> Compute -> CopyOut
 * 每个 AI Core 处理若干个 tile：
 *   第 blockIdx 个核处理编号为
 *   [blockIdx * tileNumPerCore, min(numTiles, (blockIdx + 1) * tileNumPerCore))
 *   区间内的 tile；最后一个全局 tile 的实际长度由 totalLength 计算得到。
 */
#include "add_custom_tiling.h"
#include "kernel_operator.h"

namespace {

// double buffer 深度
constexpr int32_t BUFFER_NUM = 2;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                AddCustomTilingData* tiling)
    {
        this->totalLength = tiling->totalLength;
        this->tileLength = tiling->tileLength;
        this->numTiles = tiling->numTiles;
        this->tileNumPerCore = tiling->tileNumPerCore;

        uint32_t startTile = AscendC::GetBlockIdx() * this->tileNumPerCore;
        this->startTile = startTile;
        if (startTile >= this->numTiles) {
            this->myTileNum = 0;
        } else {
            uint32_t remain = this->numTiles - startTile;
            this->myTileNum =
                remain < this->tileNumPerCore ? remain : this->tileNumPerCore;
        }

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z));

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < static_cast<int32_t>(this->myTileNum); ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        uint32_t tileIndex = this->startTile + static_cast<uint32_t>(progress);
        uint64_t offset = static_cast<uint64_t>(tileIndex) * this->tileLength;
        uint32_t len = this->CalcTileLength(tileIndex);

        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        AscendC::DataCopy(xLocal, xGm[offset], len);
        AscendC::DataCopy(yLocal, yGm[offset], len);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        uint32_t tileIndex = this->startTile + static_cast<uint32_t>(progress);
        uint32_t len = this->CalcTileLength(tileIndex);
        AscendC::Add(zLocal, xLocal, yLocal, len);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        uint32_t tileIndex = this->startTile + static_cast<uint32_t>(progress);
        uint64_t offset = static_cast<uint64_t>(tileIndex) * this->tileLength;
        uint32_t len = this->CalcTileLength(tileIndex);
        AscendC::DataCopy(zGm[offset], zLocal, len);
        outQueueZ.FreeTensor(zLocal);
    }

    // 计算第 tileIndex 个 tile 的实际长度（最后一个 tile 为余量长度）
    __aicore__ inline uint32_t CalcTileLength(uint32_t tileIndex)
    {
        if (tileIndex == this->numTiles - 1) {
            return this->totalLength - tileIndex * this->tileLength;
        }
        return this->tileLength;
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<half> xGm;
    AscendC::GlobalTensor<half> yGm;
    AscendC::GlobalTensor<half> zGm;

    uint32_t totalLength = 0;
    uint32_t tileLength = 0;
    uint32_t numTiles = 0;
    uint32_t tileNumPerCore = 0;
    uint32_t startTile = 0;
    uint32_t myTileNum = 0;
};

} // namespace

// 算子执行入口
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y,
                                                 GM_ADDR z, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAdd kernelAdd;
    kernelAdd.Init(x, y, z, &tilingData);
    kernelAdd.Process();
}
