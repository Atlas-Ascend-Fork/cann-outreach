/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 *
 * 将输入按 dim 视为 [outer, axisLen, inner] 三维，分两条路径：
 *   1) inner == 1：末轴 softmax，行与行内存连续，按行分核、按 tileRows 行搬入；
 *   2) inner >  1：非末轴 softmax，按 [axisLen, tileInner] 的列 tile 处理，
 *      沿 axis 方向分块多次搬入（max / sum / normalize 三趟），核间按 tile 均分。
 * 计算统一升为 float32，最后按 CAST_RINT 转回输入 dtype。
 */

/*
 * ===================== 与非规约算子 tiling 的差别 =====================
 *
 * 对照 tanh_tiling.cpp，逐元素算子的 tiling 只需要 (1) 读总长度 (2) 算 tileNum，
 * 三五行就结束，因为它不关心维度结构。softmax 的 tiling 必须多做四件事：
 *
 * 1. 解析属性 dim（含负索引、rank=0 标量特判），把多维张量折叠成
 *    [outer, axisLen, inner] —— 决定“沿哪条轴归约”。
 * 2. 按 inner 是否为 1 走两条完全不同的切分策略（末轴按行分核 / 非末轴按 tile 分核）。
 * 3. 为 32B 对齐做 padding 计算（LpadF / LpadT / padInner），这是跨步搬运的前提。
 * 4. 先把规约指令的临时 buffer（vecBytes = 5 * padInner * 4）扣掉再分配 UB，
 *    逐元素算子没有这笔固定开销。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {

// UB 中预留的余量。规约指令（ReduceMax/ReduceSum）内部会占用临时空间，
// 且跨步搬运要求对齐余量；逐元素算子的 tiling 通常不需要这么大的 margin。
constexpr int64_t UB_MARGIN = 32 * 1024;      // 预留给 reduce 临时 buf 与对齐余量
constexpr int64_t MAX_TILE_ROWS = 4096;       // 末轴路径单次搬入行数上限
// 非末轴路径的列宽上限。列宽决定“同时并行归约多少条轴”，
// 太大会让 vecBytes（5 份 padInner）撑爆 UB；256 是实测折中值。
constexpr int64_t MAX_TILE_INNER = 256;       // 非末轴路径列宽上限
constexpr int64_t ALIGN_F32 = 8;              // 32B / 4B

static inline int64_t CeilDivI(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

static inline int64_t AlignUpI(int64_t a, int64_t b)
{
    return ((a + b - 1) / b) * b;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    // ---------------- 平台信息 ----------------
    // tiling 函数在 host 侧（CPU）运行，这里要做的第一件事是问平台要资源：
    // ubSize = 每个 AIV 核的 UB 字节数（决定一次能搬多少数据、能开几个 buffer）
    // coreNum = 可用的 AIV 核数（决定能把活切成几份并行）
    // 逐元素算子也要这一步，但它拿到 ubSize 后通常只用来算 tileNum，
    // 而 softmax 还要在此基础上先扣掉归约临时区、再做行/列两种对齐。
    uint64_t ubSize = 0;                                        // 输出：UB 总字节数
    int64_t coreNum = 0;                                        // 输出：AI Vector 核数
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);  // 取失败直接终止 tiling

    // ---------------- 输入 dtype（同时决定 tilingKey 模板实例） ----------------
    // dtype 影响两件事：① 选择哪个模板实例（ASCENDC_TPL_SEL_PARAM）
    //                  ② typeSize 决定 32B 对齐的单位（fp32=8 元素，fp16=16 元素）
    auto inputDesc = context->GetInputDesc(0);                  // 取第 0 个输入的描述符
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();           // 实际 dtype
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16 && dataType != ge::DT_BF16,
        OP_LOGE(context, "Softmax only supports float32/float16/bfloat16, got %d",
                static_cast<int32_t>(dataType)),
        return ge::GRAPH_FAILED);                                // 白名单之外直接报错
    // 把 dtype 转成模板参数喂给 tiling key；这决定了编译期实例化哪份 kernel
    uint32_t DT_X = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, DT_X);
    // fp32 占 4 字节，fp16/bf16 占 2 字节；下面的所有对齐都依赖它
    int64_t typeSize = (dataType == ge::DT_FLOAT) ? 4 : 2;

    // ---------------- 形状：按 dim 折叠为 [outer, axisLen, inner] ----------------
    /*
     * 这一段是 softmax tiling 的核心，也是逐元素算子完全没有的步骤。
     * 逐元素算子只需 totalLength = 连乘 shape；这里必须知道 dim 落在第几维，
     * 因为“沿哪条轴归约”决定了：数据是否连续、分核方式、搬运 stride。
     *
     * 折叠成三维是规约算子的通用手法：
     *   dim 之前的所有维度压成 outer（各归约组互不干扰，可并行）
     *   dim 本身是 axisLen（要归约的那条轴）
     *   dim 之后的所有维度压成 inner（轴内元素在内存中的间隔）
     * inner == 1 意味着轴是连续的（末轴），inner > 1 意味着跨步访问。
     */
    const gert::StorageShape* xShape = context->GetInputShape(0);  // 第 0 个输入的 storage shape
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape& shape = xShape->GetStorageShape();         // 维度数组本体
    int64_t rank = static_cast<int64_t>(shape.GetDimNum());       // 维数 N

    int64_t dim = -1;                                             // 默认归约最后一维
    const auto* attrs = context->GetAttrs();                      // 取属性表（可能为空）
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0); // 第 0 个属性即 dim
        if (dimPtr != nullptr) {
            dim = *dimPtr;                                        // 用用户传入值覆盖默认 -1
        }
    }
    // rank == 0（标量）是特例：其 softmax 恒为 1，按长度 1 处理，
    // 否则下面的 dim 越界检查会把 0 维张量判错。
    if (rank == 0) {
        dim = 0;  // 标量视为长度 1（softmax 结果为 1）
    } else {
        // dim 合法区间是 [-rank, rank-1]
        OP_CHECK_IF(
            dim < -rank || dim > rank - 1, OP_LOGE(context, "dim %ld out of range for rank %ld", dim, rank),
            return ge::GRAPH_FAILED);
        // 负索引归一化：-1 -> rank-1。-2 这类负向非末轴也靠这一步解析。
        if (dim < 0) {
            dim += rank;
        }
    }

    int64_t outer = 1;                                            // dim 之前所有维度的乘积
    int64_t axisLen = 1;                                          // dim 这一维的大小（归约长度）
    int64_t inner = 1;                                            // dim 之后所有维度的乘积
    for (int64_t i = 0; i < dim; ++i) {
        outer *= shape.GetDim(i);                                 // 累乘前 dim 维
    }
    if (rank > 0) {
        axisLen = shape.GetDim(dim);                              // 归一化轴长度（rank=0 时保持 1）
    }
    for (int64_t i = dim + 1; i < rank; ++i) {
        inner *= shape.GetDim(i);                                 // 累乘后 dim 维
    }
    // 三个折叠维度都必须为正；空张量无法定义 softmax
    OP_CHECK_IF(axisLen <= 0 || outer <= 0 || inner <= 0,
                OP_LOGE(context, "invalid collapsed shape outer=%ld axis=%ld inner=%ld", outer, axisLen, inner),
                return ge::GRAPH_FAILED);

    // ---------------- UB 预算与切分 ----------------
    // usable 是“扣除固定余量后真正能放数据”的 UB 字节数。
    // 规约算子必须留出 UB_MARGIN：ReduceMax/ReduceSum 内部要临时区，
    // 且行/列都按 32B 对齐会有 padding 浪费。逐元素算子通常不留这么大。
    int64_t usable = static_cast<int64_t>(ubSize) - UB_MARGIN;
    if (usable < 16 * 1024) {
        // 平台 UB 太小（或 UB_MARGIN 占比过高）时的兜底：改用总量的一半，避免 usable 变负
        usable = static_cast<int64_t>(ubSize) / 2;
    }

    // tiling 结构体是 host 与 kernel 共享的契约，先填两条路径都需要的公共字段
    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->numRows = outer;                                      // kernel 里当 outer 用
    tiling->axisLen = axisLen;                                    // 归约轴长度
    tiling->innerSize = inner;                                    // == 1 走末轴，> 1 走非末轴

    int64_t usedCores = 1;                                        // 实际用到的核数，用于 SetBlockDim
    if (inner == 1) {
        // 末轴路径：每行连续；UB 布局按 32B 对齐的“行间距”组织
        /*
         * 与非末轴路径相比，这里的分核单位是“行”：一行必须整体落在一个核上，
         * 因为行内要做归约。所以 rowsPerCore = ceil(outer / coreNum)，
         * 最后可能有余核分不到行（usedCores 按实际用到的核数回收）。
         * 逐元素算子按元素均分即可，不存在“一段数据不可拆分”的约束。
         */
        int64_t LpadF = AlignUpI(axisLen, ALIGN_F32);             // 行宽按 32B/4B=8 元素对齐（fp32 buffer）
        int64_t alignT = 32 / typeSize;                           // 32B 对齐对应的元素数（fp32=8, fp16=16）
        int64_t LpadT = AlignUpI(axisLen, alignT);                // 行宽按 T 类型对齐（T buffer）
        // 每行 UB 开销 = 一份 fp32 计算 buffer（+ fp16/bf16 时的输入/输出 T buffer）
        int64_t bytesPerRow = LpadF * 4;  // fp32 计算 buffer，必须每行都有一份
        if (typeSize != 4) {
            bytesPerRow += 2 * LpadT * typeSize;  // fp16/bf16 额外两行：输入 T buffer + 输出 T buffer
        }
        // 单次搬入多少行由 UB 反推：行数越多，越能摊薄每行的固定开销
        int64_t tileRows = usable / bytesPerRow;                  // UB 能装下几行
        if (tileRows < 1) {
            tileRows = 1;                                         // 至少搬一行，否则死循环
        }
        if (tileRows > MAX_TILE_ROWS) {
            tileRows = MAX_TILE_ROWS;                             // 封顶，避免单批过久不切分影响流水
        }
        tiling->tileRows = tileRows;                              // 单次搬入行数
        tiling->rowsPerCore = CeilDivI(outer, coreNum);           // 每核行数（向上取整，最后一核可能少几行）
        // 末轴路径无需非末轴的参数，全部置 1，保证 kernel 中未使用的分支初始化空转
        tiling->tileAxis = 1;                                     // 非末轴路径专用字段，此路不使用
        tiling->tileInner = 1;                                    // 同上
        tiling->padInner = 1;                                     // 同上
        tiling->tilesInInner = 1;                                 // 同上
        tiling->totalTiles = outer;                               // 末轴路径里一个 tile 就是一行
        tiling->tilesPerCore = tiling->rowsPerCore;               // 行即 tile，故与每核行数一致
        usedCores = CeilDivI(outer, tiling->rowsPerCore);         // 行数不足时用不满所有核，回收实际核数
    } else {
        // 非末轴路径：按列 tile（每列 32B 对齐）+ 沿 axis 分块
        /*
         * 这里的分核单位是二维 tile（outer × innerTile），而不是行：
         * 一个 (outer, innerTile) 条带内部沿 axis 的整条柱子必须在一核上，
         * 而同一条带的不同 inner 列彼此独立，可以再切成 tileInner 宽的条带分给多核。
         * 这是跨步规约特有的切分自由度，逐元素算子没有。
         */
        int64_t align = 32 / typeSize;                                // 32B 对齐对应的元素数
        int64_t tileInner = inner < MAX_TILE_INNER ? inner : MAX_TILE_INNER;  // 列宽封顶，兼顾并行度与 UB
        int64_t padInner = AlignUpI(tileInner, align);            // 列宽 32B 对齐后值，并作 UB 行间距
        int64_t perRow = padInner * 4;  // 每行基线开销：fp32 计算（或 fp32 输入）buffer
        if (typeSize != 4) {
            perRow += 2 * padInner * typeSize;  // fp16/bf16 额外两行：输入 T buffer + 输出 T buffer
        }
        // 规约专用的 5 份向量累加器必须先从 UB 扣掉，剩下的才能给数据块用。
        // 逐元素算子没有这笔固定开销，UB 几乎可以全用来放数据。
        int64_t vecBytes = 5 * padInner * 4;  // accMax/accSum/invSum/tmpRow + 余量
        int64_t avail = usable - vecBytes;                         // 扣掉累加器后剩下的数据区
        if (avail < perRow) {
            avail = perRow;                                        // 兜底：至少放得下一行，避免除零/负切分
        }
        // 沿 axis 单次能搬多少行（tileAxis），保证 [tileAxis, padInner] 放得下
        int64_t tileAxis = avail / perRow;                         // 单次沿 axis 搬入的行数
        if (tileAxis > axisLen) {
            tileAxis = axisLen;                                    // 不需要切块时一次搬完
        }
        if (tileAxis < 1) {
            tileAxis = 1;                                          // 至少一行，避免死循环
        }
        tiling->tileRows = 1;                                      // 末轴路径专用字段，此路不使用
        tiling->rowsPerCore = 1;                                   // 同上（这里按 tile 分核，不按行）
        tiling->tileAxis = tileAxis;                               // 每趟沿 axis 搬入行数
        tiling->tileInner = tileInner;                             // 每趟列宽
        tiling->padInner = padInner;                               // UB 对齐后列间距
        tiling->tilesInInner = CeilDivI(inner, tileInner);         // inner 方向要切成几条列条带
        // tile 总数 = outer 行 × inner 条带数；kernel 里用 tile/tilesInInner 反解 o、用 % 取 gi
        tiling->totalTiles = outer * tiling->tilesInInner;
        tiling->tilesPerCore = CeilDivI(tiling->totalTiles, coreNum);  // 每核分多少 tile（向上取整）
        usedCores = CeilDivI(tiling->totalTiles, tiling->tilesPerCore); // 实际用到的核数
    }
    if (usedCores < 1) {
        usedCores = 1;                                             // 防御：核数不能小于 1
    }
    context->SetBlockDim(static_cast<uint32_t>(usedCores));        // 告诉运行时 launch 多少个 AIV 核

    // ---------------- workspace ----------------
    // softmax 的全部中间结果（max/sum/invSum）都在 UB 里，不需要 GM workspace。
    // 这是“轴长度能放进 UB 的分块策略”带来的好处：非末轴路径三趟重算换空间，
    // 而不是把中间结果落到 workspace。逐元素算子同样为 0，但原因不同（本来就没中间量）。
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling