# Challenge16 · ClipByValue 算子实现（p00287621，个人开发者）

## 功能

逐元素数值裁剪 `y = max(min(x, clip_value_max), clip_value_min)`。x / clip_value_min / clip_value_max 三输入同 dtype（fp32 / fp16）、同形状 `(8, 2048)`，ND 格式；输出 y 与输入同 dtype 同形状。tiling 阶段显式校验三输入 dtype 一致、元素数一致，非法输入直接失败。

## 实现路线

1. **三级切分**：tiling 数据为 `totalLength / blockLength / tileLength` 三字段——先按 shape 各维相乘得总长，以 **2048 元素单核起步粒度**递增核数（上限为平台 AIV 核数），`blockLength` 为均分向上取整，末核长度在 kernel 侧按总长钳位、空核直接返回；对标任务书「shape 各维相乘得到 totalLength → SetBlockDim 配置启动核数」。
2. **UB 预算驱动 tile**：`tileLength = min(blockLength, UB 容量)`，UB 预算按「三条 VECIN + 一条 VECOUT 队列 × 双缓冲(2) × sizeof(T)」折算并预留 1KB 系统余量，全程不申请临时缓冲 / TBuf。
3. **Min/Max 连续两次裁剪**（复用挑战 13 指令）：先 `Min(y, x, clip_value_max)` 收上界，再 `Max(y, y, clip_value_min)` 原地收下界，**输出 Tensor 兼作中间结果**，裁剪次序与 torch.clamp 一致；向量指令同流水按序执行，无额外屏障。
4. **DataCopyPad 单一路径**：出入向统一走 DataCopyPad，只搬运 `cnt * sizeof(T)` 有效字节，整块与尾块同一条代码路径，无对齐分支——配合非对齐 blockLength 切分天然覆盖任意形状，尾段不越界读写相邻张量。
5. **模板选择**：tilingKey 按 dtype 经 `GET_TPL_TILING_KEY` 选择 half / float 模板实例（开源仓 Tiling 模板化编程规范，与官方 06.03 章节答案同款范式），workspace 为 0，tiling 数据大小显式 `SetDataSize`。

## 与常见实现的差异

- 不做「对齐快路径 + 尾段回退」双路径：本实现 blockLength 不做 32B 对齐，直接全程 DataCopyPad，路径唯一、分支为零，正确性覆盖整块/尾块/任意核间偏移；
- tiling 阶段校验三输入 dtype 一致性（逐元素三输入算子 dtype 不一致时按统一 dtype 解释地址会静默读错数据）；
- op_host UT 期望值与实现同源推演，另覆盖非整除尾块用例。

## 验证

- op_host UT 覆盖 4 个用例：fp32/fp16 整块 (8,2048)、fp32 多核 (256,1024)、fp32 非整除尾块 (7,1000)，校验 tilingKey / tiling 数据 / workspace；
- kernel UT 在 CPU 仿真（tikicpulib）下单核整块运行 fp32 实例并落盘 y.bin，经 samples/sample.py 与参考实现逐字节比对（reference 直接在输入 dtype 上做 min/max，无 dtype 升位）；
- NPU 侧经 build.sh -e 跑 samples 首测试点与参考实现比对。

## 交付内容

`code/exercises/` 为开源仓规范化算子包（op_host / op_kernel / examples / samples / tests）。
