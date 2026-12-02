# Atanh 算子工程

基于 Ascend C 框架实现的反双曲正切算子：`z = atanh(x)`。

- **算子名称**：Atanh
- **输入输出**：1 输入（x）、1 输出（z）
- **Shape**：4 维，如 `[N4, N3, N2, N1]`
- **数据类型**：float16
- **数据格式**：ND

## 工程结构

```
atanh/
├── op_host/                 # Host 侧代码
│   ├── atanh.cpp            #   算子原型注册、shape/类型推导、Tiling 实现
│   └── atanh_tiling.h       #   Tiling 数据结构定义
├── op_kernel/               # Kernel 侧代码
│   └── atanh.cpp            #   Ascend C 核函数实现（Atanh API，三级流水）
├── scripts/                 # 测试脚本
│   ├── gen_data.py          #   测试数据与精度基准生成
│   └── verify_result.py     #   输出与基准的精度比对
├── build.sh                 # 编译入口脚本
├── CMakeLists.txt           # 工程编译配置
└── README.md
```

## 编译

```bash
# 1. source CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 编译（-v 为实际芯片型号，npu-smi info 可查）
bash build.sh -v Ascend910B4

# 编译产物输出到 build_out/ 目录
```

## 运行验证

```bash
# 1. 生成输入数据与精度基准（默认 1024 个元素）
python3 scripts/gen_data.py 1024

# 2. 运行算子（将 result_z.bin 输出到 scripts/ 目录后）进行精度比对
python3 scripts/verify_result.py
```

## 实现说明

- 并行策略：8 个 AI Core 并行（BLOCK_DIM=8），每核数据分 8 块（TILE_NUM=8），
  双缓冲（BUFFER_NUM=2）实现搬入/计算/搬出三级流水。
- 4 维 ND 张量展平为一维总量 N4*N3*N2*N1 处理，Kernel 直接调用 Ascend C 向量
  数学 API `Atanh` 逐元素计算。
- 注意：当前 Tiling 假设总数据量可被 BLOCK_DIM × TILE_NUM × BUFFER_NUM（128）
  整除，不整除的 shape 需补充尾块处理。
