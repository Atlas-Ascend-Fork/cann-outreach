#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

namespace NsAddCustom {
constexpr int32_t BUFFER_NUM = 2;  // 队列双缓冲，支持 CopyIn/Compute/CopyOut 三级流水

// 单块最大元素数：2048 个 half = 4096 字节，为 32 字节（data block）整数倍。
// 由 TilingData.tileLength 字段下发，Host 侧与此常量保持一致。
constexpr uint32_t TILE_LENGTH = 2048;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化：设置本核 Global Memory 起始地址与长度，为各队列申请 UB 内存
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileLength)
    {
        const uint32_t blockNum = GetBlockNum();
        const uint32_t coreId = GetBlockIdx();
        // 按整块分配，每个核区间连续，仅最后一个有效核可能有尾块。
        const uint32_t tiles = 1U + (totalLength - 1U) / tileLength;
        const uint32_t base = tiles / blockNum;
        const uint32_t extra = tiles % blockNum;
        const uint32_t first = base * coreId + (coreId < extra ? coreId : extra);
        const uint32_t end = first + base + (coreId < extra ? 1U : 0U);
        coreOffset_ = first * tileLength;
        coreLen_ = (end == tiles ? totalLength : end * tileLength) - coreOffset_;
        xGm.SetGlobalBuffer((__gm__ half *)x + coreOffset_, coreLen_);
        yGm.SetGlobalBuffer((__gm__ half *)y + coreOffset_, coreLen_);
        zGm.SetGlobalBuffer((__gm__ half *)z + coreOffset_, coreLen_);

        // TPipe 为队列分配 UB 内存，单位是字节；双缓冲，每块最多 TILE_LENGTH 个 half
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));

        this->tileLength_ = tileLength;  // Host 侧下发的块长度（<= TILE_LENGTH）
    }

    // 核心处理：循环执行"搬入 -> 计算 -> 搬出"三级流水
    __aicore__ inline void Process()
    {
        uint32_t processed = 0;
        while (processed < coreLen_) {
            // 尾块收缩长度，保证每次搬移不超出本核数据范围，且长度为 32 字节整数倍或整块剩余
            const uint32_t curLen = (coreLen_ - processed > this->tileLength_)
                                         ? this->tileLength_
                                         : (coreLen_ - processed);
            CopyIn(processed, curLen);
            Compute(curLen);
            CopyOut(processed, curLen);
            processed += curLen;
        }
    }

private:
    // 搬入：Global Memory -> Local Memory(VECIN)，随后入队
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t len)
    {
        // 从队列申请 LocalTensor，容量由 InitBuffer 声明的 TILE_LENGTH 决定，len <= TILE_LENGTH 无越界
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        // 偏移与长度单位均为元素个数；按本核已处理偏移取数，长度受 coreLen_ 约束
        DataCopyExtParams params{1, len * 2U, 0, 0, 0};
        DataCopyPadExtParams<half> pad{false, 0, 0, 0};
        DataCopyPad(xLocal, xGm[offset], params, pad);
        DataCopyPad(yLocal, yGm[offset], params, pad);
        // 入队后 Compute 阶段方可出队，队列自身完成流水同步
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 计算：VECIN 出队 -> Add 逐元素相加 -> VECOUT 入队 -> 释放输入张量
    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        // 矢量加法接口：z = x + y
        Add(zLocal, xLocal, yLocal, len);
        // 结果入队后由 CopyOut 阶段出队搬回 GM
        outQueueZ.EnQue<half>(zLocal);
        // 输入张量用完即释放，供下一轮 AllocTensor 复用（双缓冲依赖此回收）
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 搬出：VECOUT 出队 -> Local Memory -> Global Memory -> 释放张量
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t len)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopyExtParams params{1, len * 2U, 0, 0, 0};
        DataCopyPad(zGm[offset], zLocal, params);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;                                       // 统一内存/事件资源管理
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;      // 输入 x 队列
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueY;      // 输入 y 队列
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ;    // 输出 z 队列

    GlobalTensor<half> xGm;   // 管理 x 的 Global Memory 地址
    GlobalTensor<half> yGm;   // 管理 y 的 Global Memory 地址
    GlobalTensor<half> zGm;   // 管理 z 的 Global Memory 地址

    uint32_t coreOffset_ = 0;  // 本核起始元素偏移
    uint32_t coreLen_ = 0;     // 本核处理的元素数
    uint32_t tileLength_ = 0;  // 核内块长度（Host 侧下发，<= TILE_LENGTH）
};
}  // namespace NsAddCustom

// 核函数入口：参数顺序必须为"输入、输出、workspace、tiling"，与 OpDef 声明一致，不可调整。
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    // 注册标准 C++ 语法定义的默认 TilingData 结构体（官方 REGISTER_TILING_DEFAULT/GET_TILING_DATA 用法）
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    NsAddCustom::KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileLength);
    op.Process();
}
