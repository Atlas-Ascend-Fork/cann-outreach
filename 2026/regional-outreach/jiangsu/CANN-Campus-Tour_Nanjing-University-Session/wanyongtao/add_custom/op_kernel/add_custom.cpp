#include "kernel_operator.h"
#include "add_custom_tiling.h"

// 与 op_host/add_custom.cpp 中 optiling::MAX_TILE_LENGTH 保持一致
constexpr uint32_t MAX_TILE_LENGTH = 4096;
// DataBlock 为 32 字节，float16 下 16 个元素即一个 DataBlock
constexpr uint32_t ALIGN_NUM = 16;
constexpr uint32_t EVENT_ID0 = 0;

static inline uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                uint32_t totalLength, uint32_t perBlockLength, uint32_t tileNum,
                                uint32_t tileLength)
    {
        this->blockIdx = AscendC::GetBlockIdx();
        // 末尾 Block 只处理剩余的不足 perBlockLength 的元素
        uint32_t remain = totalLength - perBlockLength * this->blockIdx;
        this->blockLength = remain < perBlockLength ? remain : perBlockLength;
        this->tileNum = tileNum;
        this->tileLength = tileLength;

        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * this->blockIdx, this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * this->blockIdx, this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * this->blockIdx, this->blockLength);
    }

    __aicore__ inline void Process()
    {
        // 为本 Block 分配 UB：三个长度为 MAX_TILE_LENGTH 的缓冲区
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, MAX_TILE_LENGTH>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, MAX_TILE_LENGTH>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, MAX_TILE_LENGTH>();

        // 初始置位：使首轮循环中的等待成为空操作
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (uint32_t i = 0; i < this->tileNum; i++) {
            uint32_t offset = i * this->tileLength;
            if (offset >= this->blockLength) {
                break;
            }
            uint32_t len = this->blockLength - offset < this->tileLength ?
                               this->blockLength - offset : this->tileLength;
            if (len % ALIGN_NUM == 0) {
                // 对齐块：标准 DataCopy 搬入，Add 后标准 DataCopy 写回
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(xLocal, xGm[offset], len);
                AscendC::DataCopy(yLocal, yGm[offset], len);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::Add(zLocal, xLocal, yLocal, len);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(zGm[offset], zLocal, len);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            } else {
                // 尾块：搬入/写回长度非 32 字节对齐，使用 DataCopyPad 非对齐搬运。
                // GM->UB 时右侧补零；UB->GM 时 dummy 数据被丢弃，仅写回有效字节。
                uint32_t paddedLen = CeilDiv(len, ALIGN_NUM) * ALIGN_NUM;
                AscendC::DataCopyExtParams copyInParams{1, len * sizeof(DTYPE_X), 0, 0};
                AscendC::DataCopyExtParams copyOutParams{1, len * sizeof(DTYPE_Z), 0, 0};
                AscendC::DataCopyPadExtParams<DTYPE_X> padParams{true, 0, 0, 0};

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopyPad(xLocal, xGm[offset], copyInParams, padParams);
                AscendC::DataCopyPad(yLocal, yGm[offset], copyInParams, padParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::Add(zLocal, xLocal, yLocal, paddedLen);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopyPad(zGm[offset], zLocal, copyOutParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockIdx;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
};

// 核函数（Kernel）入口：参数顺序为“输入、输出、workspace、tiling”，不可调整
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    AscendC::InitSocState();
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); // 仅 Vector 计算

    REGISTER_TILING_DEFAULT(AddCustomTilingData); // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);          // 反序列化 tiling 参数为结构体实例

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.perBlockLength, tilingData.tileNum,
            tilingData.tileLength);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
