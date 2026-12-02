# Relu 算子（AscendC）

基于 AscendC 框架开发的 Relu 自定义算子。

## 算子规格

| 项目 | 说明 |
|---|---|
| 算子名称 | Relu |
| 输入 | 1 个：`x`，float16 |
| 输出 | 1 个：`y`，float16，shape 与输入一致 |
| Shape | 4 维，[N4, N3, N2, N1] |
| 数据格式 | ND |
| 计算公式 | `y = max(x, 0)` |

## 目录结构

```
├── op_host/                 # host 侧代码
│   ├── relu.cpp             # 算子原型注册（输入输出、dtype、format）
│   ├── relu_infershape.cpp  # shape 推导（校验 4 维，输出与输入一致）
│   ├── relu_tiling.h        # tiling 数据结构定义
│   └── relu_tiling.cpp      # tiling 实现（按核数切分、32B 对齐）
├── op_kernel/               # device 侧代码
│   └── relu.cpp             # AscendC 核函数（双 buffer 流水）
├── scripts/                 # 测试脚本
│   ├── gen_data_ver1c.py    # 生成测试数据
│   └── verify_result.py     # 结果校验
├── build.sh                 # 一键构建脚本
├── CMakeLists.txt           # 构建配置
└── README.md
```

## 构建与运行

### 1. 构建

```bash
./build.sh                    # 使用默认路径 /usr/local/Ascend/ascend-toolkit/latest
./build.sh /path/to/ascend    # 或显式指定 CANN Toolkit 路径
```

### 2. 运行验证

```bash
# 生成测试数据（float16，默认 shape [4,3,2,4]，可传参指定 4 维 shape）
python3 scripts/gen_data_ver1c.py

# 执行算子后，校验输出
python3 scripts/verify_result.py
```

## 实现要点

- **流水设计**：kernel 采用 CopyIn → Compute → CopyOut 三阶段流水，`BUFFER_NUM=2` 双缓冲。
- **计算**：使用 AscendC `Maxs` 指令一次完成 `max(x, 0)`。
- **tiling**：按可用 AI Vector 核数切分数据，尾块单独处理，分片按 16 元素（32B/float16）对齐并限制不超过 UB 容量。
- **一致性**：tiling 结构通过 `BEGIN_TILING_DATA_DEF` 宏统一定义，host 与 kernel 共享 `op_host/relu_tiling.h`。
