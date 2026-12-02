// add_custom 算子 Kernel 侧实现（Ascend C）
// 在向量单元上计算 z = x + y：固定Tiling + 双缓冲 + 手动流水同步（SetFlag/WaitFlag）
// 说明: DTYPE_X / DTYPE_Y / DTYPE_Z 是构建时根据 Host 侧原型注册的数据类型自动生成的宏
#include "kernel_operator.h"
#include "../op_host/add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2;              // 双缓冲数
constexpr uint32_t STATIC_TILE_LENGTH = 128;   // 单块数据长度（元素个数，编译期常量）

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(
        __gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* z, uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        // 每个 AICore 处理的数据量（均分）
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // Host 侧 Tiling 需满足: blockLength / tileNum / BUFFER_NUM == 编译期 tile 长度
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength, "runtime tileLength must match template tileLength.\n");

        // 取本 AICore 负责的数据段
        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z*)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    }
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 申请 UB 工作区
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // 等待向量单元完成上一轮计算，确保 UB 工作区可复用
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            // GM -> UB: 搬运本块 x、y 数据
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 等待 MTE3（GM写出）完成，确保 zLocal 可写
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // 向量计算: z = x + y
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // UB -> GM: 写回本块计算结果
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 收尾: 等待全部流水完成
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm;
    AscendC::GlobalTensor<DTYPE_Y> yGm;
    AscendC::GlobalTensor<DTYPE_Z> zGm;
    uint32_t blockLength;
    uint32_t tileNum;
};

// 核函数入口: 参数顺序固定为“输入、输出、workspace、tiling”
extern "C" __global__ __aicore__ void add_custom(
    __gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* z, __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册TilingData结构体类型
    GET_TILING_DATA(tilingData, tiling);           // 反序列化tiling参数为结构体实例

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
