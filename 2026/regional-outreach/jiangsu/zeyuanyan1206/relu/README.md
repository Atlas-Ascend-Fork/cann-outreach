# Relu 算子（AscendC）

自定义 ReLU 激活函数算子，基于 AscendC 框架开发。

## 算子规格

| 项目 | 规格 |
|---|---|
| 算子名称 | Relu |
| 输入/输出 | 1 个输入 `x`，1 个输出 `y` |
| Shape | 4 维 `[N4, N3, N2, N1]`（逐元素，输出 shape 与输入一致） |
| 数据类型 | float16 |
| 数据格式 | ND |
| 计算逻辑 | `y = max(x, 0)` |

## 目录结构

```
relu/
├── CMakeLists.txt          # host 侧编译脚本
├── op_host/
│   ├── relu_tiling.h       # tiling 数据结构定义
│   └── relu.cpp            # 算子注册：InferShape / InferDataType / TilingFunc
├── op_kernel/
│   └── relu.cpp            # device 侧 AscendC kernel（double buffer 流水）
└── scripts/
    └── verify_result.py    # 精度验证脚本
```

## 实现说明

- **host 侧**：`ReluOp` 注册输入/输出的 dtype（float16）与 format（ND）；InferShape 直接复制输入 shape；TilingFunc 计算 4 维元素总数 `totalLength` 写入 tiling，单核处理，UB 内按 `tileNum=8` 片切分。
- **device 侧**：标准 `CopyIn → Compute → CopyOut` 三段流水，double buffer（BUFFER_NUM=2）搬运/计算并行；`Duplicate` 生成全 0 张量后 `Max(x, 0)` 实现 ReLU。

## 编译与验证（Linux + CANN 环境）

```bash
# 1. 编译（host 侧）
cd relu && mkdir -p build && cd build
cmake .. && make

# 2. 单算子验证（aclnn 方式，参考 CANN samples 的验证工程接入）
#    生成输入数据后运行算子，得到输出 bin 文件

# 3. 精度比对
python3 ../scripts/verify_result.py N4,N3,N2,N1 input.bin output.bin
```

## 注意

- kernel 入口函数名为 `relu`（与算子名对应），tiling 结构通过 `GET_TILING_DATA` 解析。
- 本工程在 Windows 上开发，需在装有 CANN Toolkit 的 Linux 环境编译运行；若 CANN 版本较旧，`op_def_registry.h` / `platform_info.h` 等头文件路径可能需按版本文档微调。
- 当前 Tiling 为单核固定分片，性能敏感场景可扩展多核切分与尾块对齐处理。
