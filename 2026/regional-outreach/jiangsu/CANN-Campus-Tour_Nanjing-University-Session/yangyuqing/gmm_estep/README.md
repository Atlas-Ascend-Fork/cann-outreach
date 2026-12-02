# gmm_estep — GMM E-step 融合算子（CPU 模拟）

高斯混合模型 E 步融合算子的 CPU 模拟实现，用于在**不安装 CANN 环境**的前提下验证算子设计与性能。Kernel 结构按 Ascend C 向量编程模型（UB 分块、向量累加、单趟融合）设计，后续可直接移植为 Ascend C 实现。

## 算子规格

```
GmmEStep(X[N×D], mu[K×D], var[K×D], logpi[K])
  -> log_prob[N×K]   # 各分量加权高斯对数概率
  -> resp[N×K]       # 职责度（对 K 做 softmax）
```

融合内容：马氏距离 → 高斯对数密度 → LogSumExp → 归一化，**单 Kernel 单趟完成**，对标现有库方案（sklearn 式多趟分立计算）省去中间张量读写。

## 目录结构

```
gmm_estep/
├── op_host/                    # Host 侧 tiling 预计算
│   └── gmm_estep_tiling.cpp    #   log(det Σ) 按 k 预计算
├── op_kernel/                  # Kernel 实现
│   ├── gmm_estep.h             #   算子规格与接口
│   └── gmm_estep.cpp           #   参考实现 / 基线 / AVX2+FMA 优化 Kernel
├── scripts/
│   └── gmm_estep_bench.cpp     # 对拍 + 性能基准驱动
├── build.sh                    # 编译脚本（含 --run 一键执行）
├── CMakeLists.txt              # CMake 构建配置
└── README.md
```

## 关键优化（对应 Ascend C Kernel 设计）

1. **算子融合**：四步计算单趟完成，输出只写一次
2. **向量化主循环**：8-wide AVX2 lanes + FMA，X 行一次性驻留模拟 UB tile，K×D 流式扫描，向量 lane 累加
3. **Host 侧预算**：`log(det Σ)` 在 op_host 预计算，不占 Device 算力

## 构建与运行

```bash
./build.sh --run                # 编译并运行默认规模（N=4000 D=128 K=64）
./build/gmm_estep_bench.exe 8000 256 64 10   # 自定义规模
```

也可用 CMake：`cmake -B build && cmake --build build`

## 验证结果（N=4000, D=128, K=64）

| 实现 | 耗时 | 吞吐 | log_prob 误差 | resp 误差 |
| --- | --- | --- | --- | --- |
| 基线（朴素标量） | 143–170 ms | ~0.8 GFLOP/s | ~1.3e-04 | ~1.7e-05 |
| **优化 Kernel** | 5.2–23 ms | 6–25 GFLOP/s | ~5.9e-05 | ~8.6e-06 |

加速比 **6.4×–28.6×**（多次运行取值区间，正确性误差稳定不变）。

**耗时波动说明**：优化 Kernel 的实测耗时呈双峰（约 5 ms 与约 21 ms 两档），推测与 AVX 频率切换/系统负载有关；基线耗时稳定。加速比下限（6.4×）取保守值即可作为设计论证依据。

## 边界说明

- 当前为 CPU 模拟（AVX2/FMA），"性能超越"以朴素标量基线为参照，不等价于实际 NPU 上超越 CANN 内置算子
- 上真机需：CANN 环境 → 按 `ascendc-direct-invoke-template` 流程移植为 Ascend C → 按生态算子精度标准对拍 → 提 Issue/SIG 评审后进 `experimental/` 目录
