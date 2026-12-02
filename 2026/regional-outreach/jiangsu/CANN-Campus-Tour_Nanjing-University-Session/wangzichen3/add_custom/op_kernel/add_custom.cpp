// =============================================================================
// add_custom 算子 Kernel 侧实现（Ascend C）
//
// 功能：z = x + y，对两个 float16、ND 格式的 2D 张量执行逐元素加法。
//
// 实现要点：
//   1. 多核切分：blockNum 个 AI Core 并行，每个核负责
//      ceil(totalLength / blockNum) 个连续元素（最后一个核处理剩余数据，
//      数据量小于 blockNum 时部分核无数据直接返回）；
//   2. 数据搬运：每核数据按 TILE_LENGTH（4096 个元素，32 字节对齐）分块，
//      使用 TQue 双缓冲（MTE2 搬入 / VEC 计算 / MTE3 搬出）流水执行；
//   3. 对齐处理：DataCopy 要求搬运长度 32 字节对齐（half 即 16 个元素的整数倍），
//      末块中不满足对齐的尾部（0~15 个元素）使用 DataCopyPad 搬运，
//      保证任意 2D 形状（元素总数任意）下结果均正确；
//   4. 核函数类型：仅使用 Vector 单元，设置默认类型为 KERNEL_TYPE_AIV_ONLY。
// =============================================================================
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

using namespace AscendC;

// 片上缓冲深度（双缓冲）
constexpr int32_t BUFFER_NUM = 2;
// 每轮搬运/计算的元素个数（4096 个 half = 8KB，满足 32 字节对齐，可按需调整）
constexpr uint32_t TILE_LENGTH = 4096;
// DataCopy 对齐粒度：half 类型下 16 个元素 = 32 字节
constexpr uint32_t ALIGN_ELE_NUM = 16;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    // 初始化：计算本核负责的数据区间，设置 Global 缓冲区与片上缓冲
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t blockNum)
    {
        // 每个 AI Core 负责 ceil(totalLength / blockNum) 个元素
        this->perCoreLength = (totalLength + blockNum - 1) / blockNum;
        uint32_t offset = this->perCoreLength * GetBlockIdx();
        if (offset >= totalLength) {
            // 总数据量小于 blockNum 时，部分核没有数据
            this->blockLength = 0;
        } else {
            uint32_t remainLength = totalLength - offset;
            this->blockLength = (this->perCoreLength < remainLength) ? this->perCoreLength : remainLength;
        }

        // 每个核只搬运自己负责的数据区间
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + offset, this->blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + offset, this->blockLength);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + offset, this->blockLength);

        // 末块（不足 TILE_LENGTH 的最后一块）中不满足 32 字节对齐的尾部元素个数
        uint32_t lastRemain = this->blockLength % TILE_LENGTH;
        this->tailAlignedLength = (lastRemain / ALIGN_ELE_NUM) * ALIGN_ELE_NUM;
        this->tailPadLength = lastRemain - this->tailAlignedLength;  // 0 ~ 15 个元素

        // 初始化片上（UB）缓冲：每个队列 BUFFER_NUM 块，每块 TILE_LENGTH 个元素
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));
    }

    // 主流程：分块完成 搬入 -> 计算 -> 搬出 的流水处理
    __aicore__ inline void Process()
    {
        if (this->blockLength == 0) {
            return;
        }

        uint32_t tileNum = (this->blockLength + TILE_LENGTH - 1) / TILE_LENGTH;
        for (uint32_t i = 0; i < tileNum; i++) {
            auto xLocal = inQueueX.AllocTensor<half>();
            auto yLocal = inQueueY.AllocTensor<half>();
            auto zLocal = outQueueZ.AllocTensor<half>();

            uint32_t offset = i * TILE_LENGTH;
            // 末块：对齐部分长度 + DataCopyPad 尾部长度
            bool isTail = (i == tileNum - 1) && (this->blockLength % TILE_LENGTH != 0);
            uint32_t alignedLength = isTail ? this->tailAlignedLength : TILE_LENGTH;
            uint32_t padLength = isTail ? this->tailPadLength : 0;

            // ---- GM -> UB：搬入 x、y ----
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if (alignedLength > 0) {
                DataCopy(xLocal, xGm[offset], alignedLength);
                DataCopy(yLocal, yGm[offset], alignedLength);
            }
            if (padLength > 0) {
                // 尾部不满足 32 字节对齐，使用 DataCopyPad 搬运（自动以 dummy 数据补齐 32B）
                DataCopyExtParams padInCopy{1, padLength * sizeof(half), 1, 1, 0};
                DataCopyPadExtParams<half> padInPad{false, 0, 0, 0};
                DataCopyPad(xLocal[alignedLength], xGm[offset + alignedLength], padInCopy, padInPad);
                DataCopyPad(yLocal[alignedLength], yGm[offset + alignedLength], padInCopy, padInPad);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

            // ---- 矢量计算：z = x + y（连续计算接口支持任意元素个数）----
            Add(zLocal, xLocal, yLocal, alignedLength + padLength);

            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            // ---- UB -> GM：搬出结果 z ----
            if (alignedLength > 0) {
                DataCopy(zGm[offset], zLocal, alignedLength);
            }
            if (padLength > 0) {
                // UB -> GM 非对齐搬运：框架自动补齐 dummy 数据并在写出时丢弃，只写回有效数据
                DataCopyExtParams padOutCopy{1, padLength * sizeof(half), 1, 1, 0};
                DataCopyPad(zGm[offset + alignedLength], zLocal[alignedLength], padOutCopy);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 等待所有搬运完成后再结束核函数
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    TPipe pipe;
    TQue<QuePos::VECIN, TQueMem::UB, half, BUFFER_NUM> inQueueX;
    TQue<QuePos::VECIN, TQueMem::UB, half, BUFFER_NUM> inQueueY;
    TQue<QuePos::VECOUT, TQueMem::UB, half, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    uint32_t perCoreLength = 0;      // 每个核负责的元素个数
    uint32_t blockLength = 0;        // 本核实际负责的元素个数
    uint32_t tailAlignedLength = 0;  // 末块中 32 字节对齐部分长度（元素个数）
    uint32_t tailPadLength = 0;      // 末块中需 DataCopyPad 搬运的尾部长度（元素个数）
};

// 核函数入口：参数顺序为「输入、输出、workspace、tiling」，不可调整
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    AscendC::InitSocState();
    // 仅执行 Vector 计算，将默认核函数类型设置为 AIV，避免 Cube 单元空等
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // 注册默认 Tiling 数据结构，并解析 Tiling 参数
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.blockNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
