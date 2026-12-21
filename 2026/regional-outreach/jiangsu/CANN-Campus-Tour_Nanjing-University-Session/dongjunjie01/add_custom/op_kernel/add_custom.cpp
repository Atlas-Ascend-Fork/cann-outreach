/**
 * add_custom.cpp
 *
 * AddCustom 算子 Kernel 侧实现（Ascend C）。
 * 算子功能：z = x + y（逐元素加法）
 * 约束：x、y、z 均为 2 维张量（如 [N2, N1]），数据类型 float16，数据格式 ND
 *
 * 实现要点：
 *  - 每个核处理一段连续数据，块内再按 TILE_LENGTH 分块循环搬运与计算
 *  - 使用双缓冲（BUFFER_NUM = 2）实现 MTE2 搬运与 Vector 计算流水
 *  - 最后一块可能不足 TILE_LENGTH，通过 mask 处理
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

namespace {
// 单块最大元素个数，需与 Host 侧 Tiling 中的 TILE_LENGTH 保持一致
constexpr uint32_t TILE_LENGTH = 8 * 1024;
// 双缓冲数量
constexpr int32_t BUFFER_NUM = 2;
} // namespace

template <typename T>
class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                               uint32_t perCoreNum, uint32_t tileNum)
    {
        // 每个核根据 blockIdx 偏移，处理属于自己的一段连续数据
        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t offset = blockIdx * perCoreNum;

        xGm.SetGlobalBuffer((__gm__ T *)x + offset, perCoreNum);
        yGm.SetGlobalBuffer((__gm__ T *)y + offset, perCoreNum);
        zGm.SetGlobalBuffer((__gm__ T *)z + offset, perCoreNum);

        this->perCoreNum = perCoreNum;
        this->tileNum = tileNum;

        // 申请 UB 空间：输入 x、y 与输出 z 各一块，双缓冲
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(T));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(T));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        uint32_t processedLength = 0;
        for (uint32_t i = 0; i < this->tileNum; i++) {
            // 当前块实际元素个数（最后一块可能不足 TILE_LENGTH）
            uint32_t curLen = this->perCoreNum - processedLength;
            curLen = (curLen < TILE_LENGTH) ? curLen : TILE_LENGTH;
            processedLength += curLen;

            // 1. 搬入：将 x、y 的当前块从 GM 搬到 UB
            CopyIn(i, curLen);
            // 2. 计算：执行逐元素加法 z = x + y
            Compute(i, curLen);
            // 3. 搬出：将结果 z 从 UB 搬回 GM
            CopyOut(i, curLen);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t index, uint32_t curLen)
    {
        AscendC::LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
        AscendC::LocalTensor<T> yLocal = inQueueY.AllocTensor<T>();

        AscendC::DataCopy(xLocal, xGm[index * TILE_LENGTH], curLen);
        AscendC::DataCopy(yLocal, yGm[index * TILE_LENGTH], curLen);

        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t index, uint32_t curLen)
    {
        AscendC::LocalTensor<T> xLocal = inQueueX.DeQue<T>();
        AscendC::LocalTensor<T> yLocal = inQueueY.DeQue<T>();
        AscendC::LocalTensor<T> zLocal = outQueueZ.AllocTensor<T>();

        // 逐元素加法；curLen 不足 TILE_LENGTH 时用 mask 限定有效范围
        if (curLen < TILE_LENGTH) {
            AscendC::LocalTensor<AscendC::Mask<T>> maskLocal;
            pipe.AllocTensorRaw(maskLocal, sizeof(AscendC::Mask<T>));
            AscendC::Duplicate(maskLocal, 0, curLen);
            AscendC::Add<T>(zLocal, xLocal, yLocal, curLen, maskLocal);
        } else {
            AscendC::Add<T>(zLocal, xLocal, yLocal, curLen);
        }

        outQueueZ.EnQue<T>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t index, uint32_t curLen)
    {
        AscendC::LocalTensor<T> zLocal = outQueueZ.DeQue<T>();
        AscendC::DataCopy(zGm[index * TILE_LENGTH], zLocal, curLen);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> yGm;
    AscendC::GlobalTensor<T> zGm;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QUE_POSITION::QUEUE_TYPE::NORMAL, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QUE_POSITION::QUEUE_TYPE::NORMAL, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::QUE_POSITION::QUEUE_TYPE::NORMAL, BUFFER_NUM> outQueueZ;
    uint32_t perCoreNum;
    uint32_t tileNum;
};

extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                                 __gm__ uint8_t *z, __gm__ uint8_t *workspace,
                                                 __gm__ uint8_t *tiling)
{
    // 反序列化 TilingData
    optiling::AddCustomTilingData tilingData;
    AscendC::Tp::SetGlobalPath(tiling);
    tilingData = *reinterpret_cast<optiling::AddCustomTilingData *>(tiling);

    // 实例化核函数对象并执行（DTYPE 由构建系统根据原型注册的数据类型生成，此处以 float 为例）
    KernelAddCustom<half> op;
    op.Init(x, y, z, tilingData.perCoreNum, tilingData.tileNum);
    op.Process();
}