/**
 * @file add_custom.cpp
 * @brief add_custom 算子核函数（Kernel）侧实现。
 *
 * 功能：z = x + y，逐元素加法（float16，ND 格式，2 维 [N2, N1]）。
 *
 * 实现要点：
 *  - 多核切分：Host 侧 SetSimdNumBlocks 决定启动核数，Kernel 侧按
 *    GetBlockNum()/GetBlockIdx() 将总数据量均匀切分为若干连续段，
 *    每核处理自己的一段（向上取整 + 尾段截断，保证不重不漏）。
 *  - 核内切块：每核数据再按 tileLength 个元素一块循环处理，尾块按实际长度。
 *  - 向量化：计算使用 AscendC 向量指令 Add（批量，无标量循环）。
 *  - 双缓冲：TPipe/TQue 队列 InitBuffer 分配 2 组缓冲，
 *    使 搬入(GM->UB) / 计算(UB) / 搬出(UB->GM) 跨数据块流水重叠。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

/// 双缓冲组数：输入/输出队列各 2 组，实现 Ping/Pong 流水
constexpr uint32_t BUFFER_NUM = 2;

namespace {
/// 设备端安全的两值取小（避免依赖宿主标准库）
__aicore__ inline uint32_t U32Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
}  // namespace

/**
 * 算子核心：单核完成自己负责数据段上的 z = x + y
 * @param x   输入 x 全局地址（uint8 字节指针，内部按 half 解释）
 * @param y   输入 y 全局地址
 * @param z   输出 z 全局地址
 * @param totalLength  张量总元素数
 * @param tileLength   主块（tile）元素数
 */
__aicore__ inline void AddCustomKernel(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                                       uint32_t totalLength, uint32_t tileLength)
{
    TPipe pipe;
    TQue<QuePosition::VECIN, 0> xQue;   // inplace 模式（depth=0）+ TPipe 双缓冲
    TQue<QuePosition::VECIN, 0> yQue;
    TQue<QuePosition::VECOUT, 0> zQue;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;
    LocalTensor<half> xLocal;
    LocalTensor<half> yLocal;
    LocalTensor<half> zLocal;

    // ---------- 多核切分：确定本核负责的连续数据段 ----------
    uint32_t blockNum = GetBlockNum();
    if (blockNum == 0) {
        blockNum = 1;
    }
    uint32_t blockIdx = GetBlockIdx();
    uint32_t blockLength = (totalLength + blockNum - 1) / blockNum;  // 每核元素数（向上取整）
    uint32_t start = blockIdx * blockLength;                          // 本核段起始（元素）
    uint32_t thisLength = (start < totalLength) ? U32Min(blockLength, totalLength - start) : 0;

    // GlobalTensor 指向本核负责的段（half 指针偏移 start 个元素）
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + start, thisLength);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y) + start, thisLength);
    zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z) + start, thisLength);

    // 本核内分块数（向上取整；尾块在循环内按实际长度处理）
    uint32_t tileNum = (thisLength == 0) ? 0 : (thisLength + tileLength - 1) / tileLength;

    // 初始化队列缓冲：num=2 开启双缓冲，单块容量 tileLength 个 half
    pipe.InitBuffer(xQue, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(yQue, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(zQue, BUFFER_NUM, tileLength * sizeof(half));

    // ---------- 逐块处理：CopyIn(GM->UB) -> Add(向量) -> CopyOut(UB->GM) ----------
    for (uint32_t i = 0; i < tileNum; ++i) {
        uint32_t offset = i * tileLength;             // 本块在本核段内的元素偏移
        uint32_t len = U32Min(tileLength, thisLength - offset);  // 本块实际长度（尾块 < tileLength）

        // 1) CopyIn：x、y 从 GM 搬入 UB
        xQue.AllocTensor<half>(xLocal);
        yQue.AllocTensor<half>(yLocal);
        DataCopy(xLocal, xGm[offset], len);
        DataCopy(yLocal, yGm[offset], len);
        xQue.EnQue(xLocal);
        yQue.EnQue(yLocal);

        // 2) Compute：向量指令 z = x + y（批量向量化，无标量循环）
        xQue.DeQue<half>(xLocal);
        yQue.DeQue<half>(yLocal);
        zQue.AllocTensor<half>(zLocal);
        Add(zLocal, xLocal, yLocal, len);
        zQue.EnQue<half>(zLocal);
        xQue.FreeTensor(xLocal);
        yQue.FreeTensor(yLocal);

        // 3) CopyOut：z 从 UB 搬回 GM
        zQue.DeQue<half>(zLocal);
        DataCopy(zGm[offset], zLocal, len);
        zQue.FreeTensor(zLocal);
    }

    // 等待本核所有异步搬运/计算完成，保证结果全部写回 GM
    PipeBarrier<PIPE_ALL>();
}

/**
 * 核函数入口（extern "C"，C 链接规则）。
 * 参数顺序由框架固定为：输入、输出、workspace、tiling，不可调整。
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    InitSocState();

    // 注册默认 TilingData 结构体类型，并解析 tiling 参数
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    AddCustomKernel(reinterpret_cast<__gm__ uint8_t *>(x),
                    reinterpret_cast<__gm__ uint8_t *>(y),
                    reinterpret_cast<__gm__ uint8_t *>(z),
                    tilingData.totalLength,
                    tilingData.tileLength);
}
