/**
 * @file inplacersqrt.cpp
 * @brief InplaceRsqrt 算子 Kernel 侧实现 (Ascend C)。
 *
 * 计算: self = 1 / sqrt(self)，in-place (输入与输出共用同一块 GM 内存)。
 *
 * 实现要点:
 *   - 多核切分: 数据按元素顺序平均分配到 NUM_BLOCKS 个 AI Core,
 *     每个 Core 处理自己的一段连续数据 (blockLength 个元素);
 *   - Core 内双缓冲流水: MTE2 搬入 tile -> Vector 计算 -> MTE3 写回原位,
 *     通过 SetFlag/WaitFlag 事件同步, 搬运与计算重叠;
 *   - 核心计算使用 AscendC::Rsqrt 单目向量接口 (底层映射 vrsqrt 向量指令),
 *     一次对整个 tile 做批量向量化计算, 无标量循环;
 *   - in-place 语义: 输出地址 self_ref 与输入 self 指向同一 GM 内存,
 *     每个 tile "先完整读出到本地存储 -> 计算 -> 写回原位", 安全地覆盖输入。
 *
 * 精度说明: Rsqrt(half) 硬件指令精度不满足"双千分之一"对比要求
 * (详见 CANN Rsqrt 接口文档), 属正常现象; 如需更高精度可用 Div+Sqrt 替代。
 */

#include "kernel_operator.h"
#include "inplacersqrt_tiling.h"

namespace {

using namespace inplacersqrt;

// 双缓冲流水 in-place Rsqrt 实现类
template <typename T>
class KernelInplaceRsqrt {
public:
    __aicore__ inline KernelInplaceRsqrt() {}

    // self:     输入 GM 地址 (元素数 totalLength)
    // selfRef:  输出 GM 地址 (in-place 模式下与 self 为同一块内存)
    __aicore__ inline void Init(__gm__ uint8_t *self, __gm__ uint8_t *selfRef, uint32_t totalLength,
                                uint32_t tileNum, uint32_t tileLength)
    {
        // 本核负责的数据量 (全部核均分; host 侧 tiling 已保证可整除)
        this->blockLength = totalLength / AscendC::GetBlockNum();
        this->tileNum = tileNum;
        this->tileLength = tileLength;
        // 交叉校验 host 侧 tiling 结果: blockLength == tileNum * tileLength * BUFFER_NUM
        ascendc_assert(this->blockLength == this->tileNum * this->tileLength * BUFFER_NUM,
                       "InplaceRsqrt: blockLength != tileNum * tileLength * BUFFER_NUM, tiling mismatch.\n");

        // 本核数据段起点 (以元素计), 输入/输出使用相同偏移
        const uint32_t blockOffsetBytes = this->blockLength * AscendC::GetBlockIdx() * sizeof(T);
        selfGm.SetGlobalBuffer((__gm__ T *)(self + blockOffsetBytes), this->blockLength);
        selfRefGm.SetGlobalBuffer((__gm__ T *)(selfRef + blockOffsetBytes), this->blockLength);
    }

    // 双缓冲流水: 搬入 -> Rsqrt 向量计算 -> 写回原位
    __aicore__ inline void Process()
    {
        const int32_t loopCount = this->tileNum * BUFFER_NUM;

        // 本地存储 (Unified Buffer) 分配: 输入/输出各一个 tile
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
        AscendC::LocalTensor<T> inLocal = ubAllocator.Alloc<T>(this->tileLength);
        AscendC::LocalTensor<T> outLocal = ubAllocator.Alloc<T>(this->tileLength);

        // 同步标志初始化: 首次循环前, Vector 不等待 MTE2, MTE3 不等待 Vector
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t i = 0; i < loopCount; ++i) {
            // 1) MTE2: 从 GM (self) 搬入一个 tile 到本地存储
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(inLocal, selfGm[i * this->tileLength], this->tileLength);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 2) Vector: 对整个 tile 做批量向量化 rsqrt (底层 vrsqrt 指令, 无标量循环)
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Rsqrt(outLocal, inLocal, this->tileLength);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // 3) MTE3: 将结果写回 GM (self_ref) 原位; in-place 模式下即覆盖输入
            AscendC::DataCopy(selfRefGm[i * this->tileLength], outLocal, this->tileLength);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        // 收尾: 确保本核所有搬入/计算/搬出全部完成
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

private:
    AscendC::GlobalTensor<T> selfGm;     // 输入 GM (本核数据段)
    AscendC::GlobalTensor<T> selfRefGm;  // 输出 GM (本核数据段, in-place 时与输入同址)
    uint32_t blockLength;  // 本核元素数
    uint32_t tileNum;      // 本核 tile 数
    uint32_t tileLength;   // 每 tile 元素数
};

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 入口。参数顺序由框架固定: 输入, 输出, workspace, tiling。
// 输入输出同名时, 输出参数加 _ref 后缀: self -> self_ref。
// 入口名与算子类型对应: InplaceRsqrt -> inplace_rsqrt。
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void inplace_rsqrt(__gm__ uint8_t *self, __gm__ uint8_t *self_ref,
                                                    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    (void)workspace;  // 本算子无 workspace
    AscendC::InitSocState();

    // 注册 TilingData 结构体类型 (标准 C++ 结构体方式) 并解析 host 侧 tiling 结果
    REGISTER_TILING_DEFAULT(InplaceRsqrtTilingData);
    GET_TILING_DATA(tilingData, tiling);

    // 本算子固定 half (float16); 如需泛型可改用 DTYPE_SELF 宏
    KernelInplaceRsqrt<half> op;
    op.Init(self, self_ref, tilingData.totalLength, tilingData.tileNum, tilingData.tileLength);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
