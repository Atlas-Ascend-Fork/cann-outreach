/**
 * @file relu.cpp
 * @brief Relu算子核函数（Kernel）实现（AscendC）
 *
 * 计算定义：y = max(x, 0)，逐元素计算。
 *  - 数据类型：float16（DTYPE_X / DTYPE_Y 由构建系统根据算子原型生成的宏）
 *  - 数据格式：ND（按一维连续内存处理，天然支持4维形状 [N4, N3, N2, N1]）
 *  - 并行策略：Host侧Tiling决定启动核数，Kernel侧按 GetBlockNum() 均分数据，
 *    每核再按 tileLength 元素分块循环，尾块按实际剩余量处理（无越界）。
 *
 * 流水：GM -> UB (MTE2) -> V计算 -> UB -> GM (MTE3)，
 * 通过 SetFlag/WaitFlag 管理 V、MTE2、MTE3 之间的先后依赖。
 */
#include "kernel_operator.h"
#include "relu_tiling.h"

// 单块（tile）最大元素个数：决定UB分配大小。
// fp16下 xLocal + yLocal 共 2 * MAX_TILE_LENGTH * 2 = 4KB，远小于UB容量。
// 必须 >= Host侧Tiling设置的 tileLength。
constexpr uint32_t MAX_TILE_LENGTH = 1024;

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData &tiling)
    {
        totalLength_ = tiling.totalLength;
        tileLength_ = tiling.tileLength;
        blockNum_ = AscendC::GetBlockNum();
        coreId_ = AscendC::GetBlockIdx();

        // 每核标称处理 ceil(totalLength / blockNum) 个元素，尾部由 totalLength 截断：
        //   核i负责 [i * perCoreLen_, min((i+1) * perCoreLen_, totalLength_))
        perCoreLen_ = (totalLength_ + blockNum_ - 1) / blockNum_;
        coreStart_ = static_cast<int64_t>(coreId_) * perCoreLen_;
        coreLen_ = 0;
        if (coreStart_ < totalLength_) {
            coreLen_ = totalLength_ - coreStart_;
            if (coreLen_ > perCoreLen_) {
                coreLen_ = perCoreLen_;
            }
        }

        ascendc_assert(tileLength_ > 0 && tileLength_ <= MAX_TILE_LENGTH,
                       "tileLength must be in (0, MAX_TILE_LENGTH].\n");

        if (coreLen_ > 0) {
            xGm_.SetGlobalBuffer((__gm__ DTYPE_X *)x + coreStart_, static_cast<uint32_t>(coreLen_));
            yGm_.SetGlobalBuffer((__gm__ DTYPE_Y *)y + coreStart_, static_cast<uint32_t>(coreLen_));
        }
    }

    __aicore__ inline void Process()
    {
        if (coreLen_ <= 0) {
            // 当前核没有分到数据（totalLength < blockNum 时的高编号核），直接返回
            return;
        }

        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, MAX_TILE_LENGTH>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, MAX_TILE_LENGTH>();

        // 预置两个标志：循环内首次 WaitFlag(V_MTE2) / WaitFlag(MTE3_V) 无需等待
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        int32_t offset = 0;
        int64_t remaining = coreLen_;
        while (remaining > 0) {
            int32_t iterLen = (remaining < tileLength_) ? static_cast<int32_t>(remaining)
                                                        : static_cast<int32_t>(tileLength_);

            // 1) GM -> UB（MTE2搬入）
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(xLocal, xGm_[offset], iterLen);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 2) UB计算（V流水）：y = max(x, 0)
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Relu(yLocal, xLocal, iterLen);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // 3) UB -> GM（MTE3搬出）
            AscendC::DataCopy(yGm_[offset], yLocal, iterLen);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            offset += iterLen;
            remaining -= iterLen;
        }
    }

private:
    AscendC::GlobalTensor<DTYPE_X> xGm_;
    AscendC::GlobalTensor<DTYPE_Y> yGm_;
    int64_t totalLength_ = 0;
    int64_t perCoreLen_ = 0;
    int64_t coreStart_ = 0;
    int64_t coreLen_ = 0;
    uint32_t tileLength_ = 0;
    int32_t blockNum_ = 0;
    int32_t coreId_ = 0;
};

/**
 * @brief 核函数入口。函数名 relu 为算子类型 Relu 的小写形式（框架按命名规则匹配）。
 *
 * @param[in]  x         输入张量GM地址
 * @param[out] y         输出张量GM地址
 * @param[in]  workspace workspace（本算子未使用；入口参数中位置必须在tiling之前）
 * @param[in]  tiling    TilingData数据GM地址
 */
extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(ReluTilingData);  // 注册TilingData结构体类型
    GET_TILING_DATA(tilingData, tiling);      // 反序列化tiling参数为结构体实例

    KernelRelu op;
    op.Init(x, y, tilingData);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
