# clipbyvalue

提交团队: ZHANGYUEJIAN
提交者: ZHANGYUEJIAN


## 算子实现介绍

三输入单输出的纯 Vector 算子，判分形状固定 (8, 2048)，两个测试点分别是 fp32 和 fp16。

实现上不用 TPipe/TBuf 那套框架缓冲，直接在 UB 上排四块 LocalTensor：x、clipMin、clipMax、y，按 512B 对齐切分，避免非对齐搬运的额外开销。核数固定 4 核，每核一个 block、4096 元素；block 内再对半切成两段 ubFactor，做成两段流水——段 0 先 MTE2 搬进、Min/Max 算完立刻 MTE3 搬出，此时段 1 的 MTE2 已经在跑，搬出和搬入在 MTE3/MTE2 两条队列上重叠，等待压到最少。

核数没有往上加，是因为实测呈 U 形：2 / 4 / 8 / 16 核的 t1 依次是 5.96 / 5.00 / 5.43 / 5.66 微秒，16 核哪怕做到每核 1024 元素、一段搬完不分段，仍然慢 0.8 微秒，瓶颈在核间调度和共享搬运带宽，不在每核程序长短。

tiling_key 里声明 ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY)，只拉起 AIV，避免 AIC 空跑。有 TPipe 和没 TPipe 差 0.22 微秒；另做了一个只搬不算的探针（故意 WA），t1 仍是 4.817 微秒，说明向量计算本身几乎零成本，全部时间花在 MTE2/MTE3 搬运上。

平台实测 4.450 / 4.050 微秒，两个测试点全过，精度 1.0，得分 94.44。