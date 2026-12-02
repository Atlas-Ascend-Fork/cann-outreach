/**
 * @file add_custom.cpp
 * @brief AddCustom（add_custom）算子 Kernel 侧实现（Ascend C）
 *
 * 算子功能：z = x + y（逐元素加法）
 * - x、y、z 均为 2 维（如 [N2, N1]）float16、ND 格式张量
 *
 * 实现思路：
 *   1. 将数据按 block（AI Core）均分，每个 block 负责等长一段（blockLength = totalLength / 块数）；
 *   2. 每个 block 内部将数据段再切分为 tileLength 大小的分块，
 *      通过双缓冲流水（SetFlag / WaitFlag）使 GM<->UB 数据搬运与矢量计算重叠执行；
 *   3. 使用 Ascend C 高阶 API Add 完成逐元素加法。
 *
 * 规模约束（需与 Host 侧 Tiling 保持一致）：
 *   totalLength = NUM_BLOCKS * TILE_NUM * BUFFER_NUM * STATIC_TILE_LENGTH
 *               = 8 * 8 * 2 * 128 = 16384
 *   例如输入 shape 可为 [8, 2048]。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

constexpr int32_t BUFFER_NUM = 2;           // 流水缓冲级数（双缓冲）
constexpr uint32_t STATIC_TILE_LENGTH = 128; // 每个分块大小（元素个数），由 Host 侧规模约束决定

template <uint32_t tileLength>
class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    /**
     * @brief 初始化：计算本 block 负责的数据段，并绑定 GM 张量
     */
    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* z,
                                uint32_t totalLength, uint32_t tileNum)
    {
        ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
        // 本 block（AI Core）负责的数据长度
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        // 运行时分块长度必须与模板参数一致，保证数据量可整除且 UB 不越界
        uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
        ascendc_assert(runtimeTileLength == tileLength,
                       "runtime tileLength must match template tileLength.\n");

        // 每个 block 只处理自己的数据段：GM 起始偏移 = blockLength * 当前 block 编号
        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z*)z + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    }

    /**
     * @brief 主流程：搬运-计算-回写 双缓冲流水
     */
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 申请 UB 本地张量：x、y 输入缓冲与 z 输出缓冲
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

        // 流水启动前先置位，使首轮循环的等待直接通过
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; i++) {
            // 等待上一轮矢量计算（V）读完 xLocal/yLocal，MTE2 才能搬运下一批数据
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            // MTE2：x、y 从 GM 搬运到 UB
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);

            // 通知 MTE2 搬运完成，并等待搬运真正结束
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 等待上一轮 MTE3（z 回写 GM）读完 zLocal，矢量核才能写入新结果
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // V 核：逐元素加法 z = x + y
            AscendC::Add(zLocal, xLocal, yLocal, tileLength);

            // 矢量计算完成：通知 MTE2 可复用 x/y 缓冲、通知 MTE3 z 缓冲已就绪
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            // MTE3 必须等矢量计算完成后再开始回写
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // MTE3：计算结果 z 从 UB 回写到 GM
            AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);

            // MTE3 搬运完成，通知矢量核 z 缓冲可复用
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 循环结束，等待所有未完成的搬运/计算
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm; // x 在 GM 上的张量（本 block 段）
    AscendC::GlobalTensor<DTYPE_Y> yGm; // y 在 GM 上的张量（本 block 段）
    AscendC::GlobalTensor<DTYPE_Z> zGm; // z 在 GM 上的张量（本 block 段）
    uint32_t blockLength;               // 本 block 负责的数据长度
    uint32_t tileNum;                   // 本 block 的分块个数
};

/**
 * @brief 核函数入口
 *
 * 函数名规则：算子类型（大驼峰）转小写下划线 —— AddCustom -> add_custom
 * 参数顺序必须为：输入、输出、workspace、tiling（框架规定，不可调整）
 */
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t* x, __gm__ uint8_t* y,
                                                 __gm__ uint8_t* z, __gm__ uint8_t* workspace,
                                                 __gm__ uint8_t* tiling)
{
    AscendC::InitSocState();

    // 注册默认 TilingData 结构体类型，并解析 Host 侧传入的 tiling 参数
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd<STATIC_TILE_LENGTH> op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
