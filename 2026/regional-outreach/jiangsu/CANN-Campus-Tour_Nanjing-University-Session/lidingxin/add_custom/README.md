# add_custom 算子

基于 Ascend C 实现的逐元素加法算子，msopgen 标准工程结构。

## 算子规格

| 项目 | 说明 |
| ---- | ---- |
| 功能 | z = x + y，逐元素加法 |
| shape | 2 维 `[N2, N1]` |
| 数据类型 | float16 |
| 数据格式 | ND |

## 目录结构

```
add_custom/
├── op_host/
│   ├── add_custom_tiling.h   # TilingData 结构定义（host/kernel 共用）
│   └── add_custom.cpp        # shape/dtype 推导、TilingFunc、算子原型注册
├── op_kernel/
│   └── add_custom.cpp        # KernelAdd 双缓冲流水实现（GET_TILING_DATA 解析 tiling）
├── scripts/
│   ├── gen_data.py           # 生成 input_x.bin / input_y.bin / golden.bin
│   └── verify_result.py      # 输出与 golden 逐元素比对
├── build.sh                  # 一键编译
├── CMakeLists.txt
└── README.md
```

## 编译

```bash
# 配置 CANN 环境（按实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 一键编译（默认 Ascend910B1）
./build.sh

# 指定昇腾型号
SOC_VERSION=Ascend310P3 ./build.sh
```

## 验证

```bash
# 1. 生成测试数据（float16, [16, 8]）
python3 scripts/gen_data.py 16 8 ./input

# 2. 在昇腾环境部署并执行算子得到输出 z.bin 后，与 golden 比对
python3 scripts/verify_result.py <输出z.bin> ./input/golden.bin
# 预期输出: verify success! total = 128
```

## 实现说明

- **并行策略**：单核执行，块内分 2 片，`BUFFER_NUM=2` 双缓冲使搬运与计算流水并行。
- **数据通路**：GM → `DataCopy` → VECIN 队列 → `Add` 指令 → VECOUT 队列 → GM。
- **Tiling**：`op_host` 中 `TilingFunc` 计算 `totalLength/tileNum` 写入 TilingData；`op_kernel` 经 `GET_TILING_DATA` 读取，两侧共享 `op_host/add_custom_tiling.h` 保证布局一致。
- **注意**：本工程按 CANN 7.x SDK 接口编写（`op_def_registry.h`、`tilingdata_base.h`、`ascendc_library`）；不同 CANN 版本接口存在差异，需对照所用版本样例微调。
