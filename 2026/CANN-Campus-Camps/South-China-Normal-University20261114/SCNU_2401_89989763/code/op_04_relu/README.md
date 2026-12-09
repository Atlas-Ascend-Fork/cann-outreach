# op_04_relu

提交团队: 华南师范大学
提交者: 杨靖杰


## 算子实现介绍

算子实现：y = max(0, x)，支持 float32 / float16，数据格式 ND。需处理的输入形状有两种：(8, 2048) 与 (2048, 2048)，对应元素总数 16384 与 4194304。

1) Host 侧 Tiling（op_host/relu_tiling.cpp）
   由 GetInputDesc(0) 取 dtype，GetInputShape(0) 的 StorageShape 逐维相乘得到 totalNum；
   经 PlatformAscendC 取 AIV 核数 coreNum 与 UB 容量 ubSize；workspace 配置为 0，
   计算全程在 UB 内完成，无需额外临时空间。

2) tilingKey 分派
   relu_tiling_key.h 声明的是模板参数 schMode，取值 {0, 1}，与 dtype 数值之间没有约定关系。
   host 侧显式映射：dtype 为 DT_FLOAT 时取 schMode = RELU_TPL_SCH_MODE_1，
   DT_FLOAT16 时取 RELU_TPL_SCH_MODE_0，再调用 ASCENDC_TPL_SEL_PARAM 选择 tiling key。
   kernel 入口 relu.cpp 按 schMode 编译期分支：MODE_1 实例化 Relu&lt;float&gt;，MODE_0 实例化
   Relu&lt;half&gt;，避免 kernel 侧运行时判断 dtype，也避免 dtype 数值落到模板列表之外而找不到实例。

3) 三层切分（totalNum / blockFactor / ubFactor）
   - totalNum：全局元素总数；
   - blockFactor：每核处理元素数，等于 totalNum / blockDim；
   - ubFactor：核内单次 UB 循环的元素数。
   32 字节对齐元素数 alignElems = 32 / sizeof(T)，fp32 为 8、fp16 为 16。blockDim 从平台
   核数向下遍历，取第一个同时满足「totalNum 能被整除」与「每核长度能被 BUFFER_NUM × alignElems
   整除」的取值，未找到则退化为 1 核。该约束保证 kernel 侧 blockLength、tileLength 均为整数，
   且每次 DataCopy 的搬运长度为 32 字节整数倍，同时不丢元素。
   单块上限先取 8KB / sizeof(T)，再按 UB 容量收紧为 ubSize / (2 × BUFFER_NUM) / sizeof(T)，
   并向下对齐到 alignElems；随后由前向后递增 tileNum，直到 blockFactor / BUFFER_NUM 能被
   tileNum 整除且商按 alignElems 对齐，最终 ubFactor = (blockFactor / BUFFER_NUM) / tileNum。
   两种形状下的实际取值：
     (8, 2048)    fp32 → blockDim 32，blockFactor 512，tileNum 1，ubFactor 256（单块 1KB）
     (8, 2048)    fp16 → blockDim 32，blockFactor 512，tileNum 1，ubFactor 256（单块 512B）
     (2048, 2048) fp32 → blockDim 32，blockFactor 131072，tileNum 32，ubFactor 2048（单块 8KB）
     (2048, 2048) fp16 → blockDim 32，blockFactor 131072，tileNum 16，ubFactor 4096（单块 8KB）

4) Kernel 侧 Init（op_kernel/relu.h）
   由 tilingData 读入 blockFactor 作为 blockLength、ubFactor 作为 tileLength，并计算
   tileNum = blockLength / tileLength / BUFFER_NUM，其中 BUFFER_NUM = 2。GlobalTensor 按
   blockFactor × GetBlockIdx() 偏移到本核负责区间后 SetGlobalBuffer 绑定输入与输出；
   inputQueueX、outputQueueY 各分配 BUFFER_NUM 块 buffer，每块 tileLength × sizeof(T)。
   若 tileLength 或 tileNum 为 0（无数据核），置 blockLength 为 0 并直接返回，不发起零长度搬运。

5) 计算流程
   Process 循环 tileNum × BUFFER_NUM 次，每次执行：
   - CopyIn：AllocTensor 从 inputQueueX 取输入 buffer，DataCopy 将 x 由 GM 搬入 UB，
     EnQue 入队；
   - Compute：从 inputQueueX DeQue 取出 xLocal，从 outputQueueY AllocTensor 取 yLocal，
     调用 AscendC 矢量指令 Maxs(yLocal, xLocal, 0, tileLength) 完成 y = max(0, x)，
     结果 EnQue 入队，并 FreeTensor 释放输入 buffer；
   - CopyOut：从 outputQueueY DeQue 取出 yLocal，DataCopy 搬回 GM，FreeTensor 释放。

6) 同步方式与资源占用
   全程依赖 TQue 的 AllocTensor / EnQue / DeQue / FreeTensor，在 MTE2（搬入）、V（计算）、
   MTE3（搬出）之间自动插入 SetFlag / WaitFlag，未手写同步指令。UB 占用为
   2 × BUFFER_NUM × tileLength × sizeof(T)（输入、输出各双缓冲），fp32 单块 8KB 时约 32KB。

7) 精度说明
   y = max(0, x) 只涉及比较与赋值，不引入任何舍入或截断，float32 与 float16 下结果均与
   golden 逐位一致，不存在溢出、NaN 或相消误差风险。
