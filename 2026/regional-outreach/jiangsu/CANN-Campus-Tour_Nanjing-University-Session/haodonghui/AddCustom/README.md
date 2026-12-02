# AddCustom 算子（add_custom）

基于 Ascend C 编程语言实现的逐元素加法自定义算子。

## 算子定义

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | `add_custom`（原型注册名 `AddCustom`） |
| 功能 | 对输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| 输入 | `x`、`y`，均为 float16，2 维 `[N2, N1]`，格式 ND |
| 输出 | `z`，float16，2 维 `[N2, N1]`，格式 ND |

## 目录结构

```
AddCustom/
├── op_kernel/
│   └── add_custom.cpp        # kernel 实现（设备侧，Vector 双流水 + 分块循环）
├── op_host/
│   ├── add_custom_tiling.h   # TilingData 结构定义
│   └── add_custom.cpp        # 算子原型注册 + InferShape + TilingFunc
├── data/
│   └── generate_data.py      # 测试数据生成脚本
├── CMakeLists.txt            # 主机侧库构建脚本
└── README.md
```

## 实现说明

- **多核切分**：元素总数 `totalLength = N2 * N1` 均分到 `BLOCK_DIM = 8` 个 AI Core，
  每核处理 `blockLength` 个元素。
- **核内分块**：每核再分 `TILE_NUM = 8` 次循环，每次处理 `tileLength` 个元素。
- **流水并行**：使用 `TPipe` 双缓冲（`BUFFER_NUM = 2`），CopyIn / Compute / CopyOut
  三级流水通过队列 `VECIN`/`VECOUT` 解耦，提升 Vector 算子吞吐。
- **约束**：当前实现假设 `totalLength` 可被 `BLOCK_DIM * TILE_NUM = 64` 整除
  （如默认测试数据 `8 * 2048 = 16384`）；不满足时需在 Tiling 中补充尾块处理。

## 验证流程

在装有 CANN Toolkit 的 Ascend 环境中：

```bash
# 1. 生成测试数据（x.bin / y.bin / golden_z.bin）
cd data && python3 generate_data.py

# 2. 编译部署
#    推荐使用 msopgen 生成自定义算子工程，将 op_host/、op_kernel/ 下文件
#    放入工程对应目录后执行 build.sh，kernel 会自动编译并部署为
#    aclnn 接口（aclnnAddCustom）。

# 3. 调用算子并比对 golden_z.bin，误差应在 float16 精度范围内。
```

## 环境

- CANN Toolkit 7.x 及以上
- 昇腾 AI 处理器（Atlas 系列，AICore Vector 硬件）
