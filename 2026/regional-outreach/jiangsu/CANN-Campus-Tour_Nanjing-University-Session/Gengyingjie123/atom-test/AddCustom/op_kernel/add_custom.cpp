// add_custom 核函数（Kernel）侧实现
// 算子语义：z = x + y（逐元素加法）
// 输入 x、y 与输出 z：2 维张量，shape [N2, N1]，数据类型 float16，数据格式 ND
// 实现范式：Ascend C 矢量编程，"搬入(MTE2) -> 计算(VEC) -> 搬出(MTE3)" 三级流水

#include "kernel_operator.h"
#include "add_custom_tiling.h"

// 队列深度（双缓冲数）
constexpr int32_t BUFFER_NUM = 2;
// 编译期分块长度（元素个数）。必须满足：
//   totalLength / GetBlockNum() / tileNum / BUFFER_NUM == STATIC_TILE_LENGTH
// 调用算子时需按此关系设置数据规模（详见 README 与 Host 侧 Tiling）。
constexpr uint32_t STATIC_TILE_LENGTH = 128;

template <uint32_t tileLength>
class KernelAdd {
 public:
  __aicore__ inline KernelAdd() {}

  // 初始化：计算每核数据长度、设置每个核的 Global Memory 起始位置
  __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                              uint32_t totalLength, uint32_t tileNum)
  {
    ascendc_assert(tileNum != 0, "tileNum can not be zero.\n");
    this->blockLength = totalLength / AscendC::GetBlockNum();
    this->tileNum = tileNum;
    uint32_t runtimeTileLength = this->blockLength / tileNum / BUFFER_NUM;
    ascendc_assert(runtimeTileLength == tileLength,
                   "runtime tileLength must match template tileLength.\n");

    // 每个核从 Global Memory 中取出自己负责的那段数据（核间并行）
    xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x + this->blockLength * AscendC::GetBlockIdx(),
                        this->blockLength);
    yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y + this->blockLength * AscendC::GetBlockIdx(),
                        this->blockLength);
    zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z + this->blockLength * AscendC::GetBlockIdx(),
                        this->blockLength);
  }

  // 核心计算：搬入 -> 计算 -> 搬出 的流水实现
  __aicore__ inline void Process()
  {
    int32_t loopCount = this->tileNum * BUFFER_NUM;

    // 手动管理片上 UB 内存（x/y/z 各一块，深度为 1，靠流水线重叠实现并行）
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
    AscendC::LocalTensor<DTYPE_X> xLocal = ubAllocator.Alloc<DTYPE_X, tileLength>();
    AscendC::LocalTensor<DTYPE_Y> yLocal = ubAllocator.Alloc<DTYPE_Y, tileLength>();
    AscendC::LocalTensor<DTYPE_Z> zLocal = ubAllocator.Alloc<DTYPE_Z, tileLength>();

    // 预置事件标志位，随后开始流水
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

    for (int32_t i = 0; i < loopCount; i++) {
      // MTE2（搬入）就绪：把当前分块从 GM 拷到 UB
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
      AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
      AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);
      // 通知 VEC 单元：搬入数据已就绪
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

      // MTE3（搬出）就绪：本块结果可被计算覆盖
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

      // 矢量单元执行加法：z = x + y
      AscendC::Add(zLocal, xLocal, yLocal, tileLength);

      // 通知 MTE2 / MTE3 单元：本块计算完成
      AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

      // 搬出：把计算结果从 UB 拷回 GM
      AscendC::DataCopy(zGm[i * tileLength], zLocal, tileLength);
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    // 等待流水完全排空
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
  }

 private:
  // 管理输入/输出在 Global Memory 上的地址
  AscendC::GlobalTensor<DTYPE_X> xGm;
  AscendC::GlobalTensor<DTYPE_Y> yGm;
  AscendC::GlobalTensor<DTYPE_Z> zGm;
  // 每个核上总计算数据长度
  uint32_t blockLength;
  // 每个核上数据分块的个数
  uint32_t tileNum;
};

// 核函数入口，参数顺序：(x, y, z, workspace, tiling)
extern "C" __global__ __aicore__ void add_custom(__gm__ uint8_t *x, __gm__ uint8_t *y,
                                                 __gm__ uint8_t *z, __gm__ uint8_t *workspace,
                                                 __gm__ uint8_t *tiling)
{
  AscendC::InitSocState();

  REGISTER_TILING_DEFAULT(AddCustomTilingData);  // 注册 TilingData 结构体类型
  GET_TILING_DATA(tilingData, tiling);           // 把 tiling 参数反序列化为结构体实例

  KernelAdd<STATIC_TILE_LENGTH> op;
  op.Init(x, y, z, tilingData.totalLength, tilingData.tileNum);
  op.Process();

  AscendC::PipeBarrier<PIPE_ALL>();
}
