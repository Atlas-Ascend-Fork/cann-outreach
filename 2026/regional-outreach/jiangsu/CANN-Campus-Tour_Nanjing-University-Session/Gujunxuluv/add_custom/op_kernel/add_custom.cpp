/**
 * @file add_custom.cpp
 * @brief add_custom 算子 AscendC Kernel 侧实现：z = x + y（逐元素加法）
 *
 * 实现方案：
 * 1. 多核切分：totalLength 个元素平均分给 GetBlockNum() 个核，
 *    余数逐个分给前 rem 个核，每核处理一段连续区间 [coreStart, coreStart + coreLen)；
 * 2. tile 切分：每核数据再按 Host 侧计算的 tileNum 切分为若干 tile，
 *    前 tileRem 个 tile 各多 1 个元素，单 tile 不超过 TILE_MAX（Host 侧保证）；
 * 3. 双缓冲流水线：BUFFER_NUM = 2，CopyIn（GM->UB）/ Compute（向量加法）/
 *    CopyOut（UB->GM）三段流水重叠，数据搬运与计算并行。
 *
 * UB 缓冲占用：3 个队列 x BUFFER_NUM x maxTileLen x sizeof(T)，
 * 由 Host 侧 TILE_MAX 保证 < 24KB，兼容 310p/910b 等芯片。
 */
#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

namespace {

// 双缓冲数量，开启 double buffer 达到流水并行
constexpr uint32_t BUFFER_NUM = 2;

template <typename T>
class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    // 初始化：解析 TilingData，计算本核数据区间，分配 UB 缓冲
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const AddCustomTilingData *tilingData)
    {
        xGM_ = (__gm__ T *)x;
        yGM_ = (__gm__ T *)y;
        zGM_ = (__gm__ T *)z;

        // 1. 多核切分
        const uint32_t coreNum = GetBlockNum();
        const uint32_t coreIdx = GetBlockIdx();
        const uint32_t base = tilingData->totalLength / coreNum;
        const uint32_t rem = tilingData->totalLength % coreNum;
        coreStart_ = coreIdx * base + (coreIdx < rem ? coreIdx : rem);
        coreLen_ = base + (coreIdx < rem ? 1 : 0);

        // 2. tile 切分
        tileNum_ = tilingData->tileNum;
        tileBase_ = coreLen_ / tileNum_;
        tileRem_ = coreLen_ % tileNum_;

        // 3. 分配 UB 缓冲（双缓冲）
        uint32_t maxTileLen = tileBase_ + (tileRem_ > 0 ? 1 : 0);
        if (maxTileLen == 0) {
            maxTileLen = 1;  // 本核无数据时占位，避免零长度分配
        }
        xBuf_ = TPipe::AllocTensor<T>(TPipeBufPosition::VECT, BUFFER_NUM * maxTileLen);
        yBuf_ = TPipe::AllocTensor<T>(TPipeBufPosition::VECT, BUFFER_NUM * maxTileLen);
        zBuf_ = TPipe::AllocTensor<T>(TPipeBufPosition::VECT, BUFFER_NUM * maxTileLen);
    }

    // 主处理函数：三段流水
    __aicore__ inline void Process()
    {
        if (coreLen_ == 0) {
            return;  // 数据量小于核数时，本核无数据
        }
        // 循环 tileNum_ + BUFFER_NUM 步，保证最后一个 tile 的 Compute/CopyOut 都被调度到
        for (uint32_t i = 0; i < tileNum_ + BUFFER_NUM; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 第 tileIdx 个 tile 在本核内的起始偏移
    __aicore__ inline uint32_t TileOffset(uint32_t tileIdx) const
    {
        return tileIdx * tileBase_ + (tileIdx < tileRem_ ? tileIdx : tileRem_);
    }

    // 第 tileIdx 个 tile 的元素个数
    __aicore__ inline uint32_t TileLength(uint32_t tileIdx) const
    {
        return tileBase_ + (tileIdx < tileRem_ ? 1 : 0);
    }

    // 数据搬入：预取第 i 个 tile（i < tileNum_）
    __aicore__ inline void CopyIn(uint32_t i)
    {
        if (i >= tileNum_) {
            return;
        }
        const uint32_t bufIdx = i % BUFFER_NUM;
        const uint32_t len = TileLength(i);
        DataCopy(xBuf_[bufIdx], xGM_ + coreStart_ + TileOffset(i), len);
        DataCopy(yBuf_[bufIdx], yGM_ + coreStart_ + TileOffset(i), len);
    }

    // 计算：对第 (i - BUFFER_NUM + 1) 个 tile 执行逐元素加法
    __aicore__ inline void Compute(uint32_t i)
    {
        if (i < BUFFER_NUM - 1) {
            return;
        }
        const uint32_t tileIdx = i - (BUFFER_NUM - 1);
        if (tileIdx >= tileNum_) {
            return;
        }
        const uint32_t bufIdx = tileIdx % BUFFER_NUM;
        Add(zBuf_[bufIdx], xBuf_[bufIdx], yBuf_[bufIdx], TileLength(tileIdx));
    }

    // 数据搬出：回写第 (i - BUFFER_NUM) 个 tile
    __aicore__ inline void CopyOut(uint32_t i)
    {
        if (i < BUFFER_NUM) {
            return;
        }
        const uint32_t tileIdx = i - BUFFER_NUM;
        if (tileIdx >= tileNum_) {
            return;
        }
        const uint32_t bufIdx = tileIdx % BUFFER_NUM;
        DataCopy(zGM_ + coreStart_ + TileOffset(tileIdx), zBuf_[bufIdx], TileLength(tileIdx));
    }

    __gm__ T *xGM_ = nullptr;
    __gm__ T *yGM_ = nullptr;
    __gm__ T *zGM_ = nullptr;
    LocalTensor<T> xBuf_;
    LocalTensor<T> yBuf_;
    LocalTensor<T> zBuf_;
    uint32_t coreStart_ = 0;
    uint32_t coreLen_ = 0;
    uint32_t tileNum_ = 0;
    uint32_t tileBase_ = 0;
    uint32_t tileRem_ = 0;
};

}  // namespace

// Kernel 入口：参数顺序必须为“输入、输出、workspace、tiling”，不可调整
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    // 注册标准 C++ 语法定义的 TilingData 结构体
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    // 解析 Host 侧传入的 tiling 数据
    GET_TILING_DATA(tilingData, tiling);

    KernelAddCustom<__half> op;
    op.Init(x, y, z, &tilingData);
    op.Process();
}
