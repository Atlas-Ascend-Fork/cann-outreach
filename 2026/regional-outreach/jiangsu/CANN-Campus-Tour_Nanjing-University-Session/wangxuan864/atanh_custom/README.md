# AtanhCustom 算子（AscendC / CANN 8.x）

- 算子: `y = atanh(x) = 0.5 * (ln(1+x) - ln(1-x))`
- 输入 x / 输出 y: **float16**, **Format=ND**, 4维 shape `[N4, N3, N2, N1]`（任意维度）
- 核函数在 fp32 域计算中间量，结果收窄回 fp16
- 值域要求: `|x| < 1`（atanh 数学定义域）

## 文件说明

```
atanh_custom/
├── atanh_custom.json              # ① 算子原型定义（msopgen 输入）
├── op_kernel/
│   ├── atanh_custom_tiling.h      # ② TilingData 结构（覆盖生成工程同名文件）
│   └── atanh_custom.cpp           # ③ 核函数实现（覆盖生成工程同名文件）
└── op_host/
    └── atanh_custom.cpp           # ④ host 侧 Tiling/shape 推导/注册（覆盖生成工程同名文件）
```

## 编译命令（在已安装 CANN 8.x 的 Linux 开发机上执行）

```bash
# 0) 环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh

cd atanh_custom

# 1) msopgen 生成算子工程（-c 的芯片型号与本机一致，可用 npu-smi info 查询，
#    如 Ascend910B1 / Ascend910B3 / Ascend310P1 等）
/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/bin/msopgen gen \
    -i atanh_custom.json -c ai_core-Ascend910B3 -lan cpp -out AtanhCustom

# 2) 用本目录的实现文件覆盖生成工程中的对应文件
cp op_kernel/atanh_custom.cpp       AtanhCustom/op_kernel/atanh_custom.cpp
cp op_kernel/atanh_custom_tiling.h  AtanhCustom/op_kernel/atanh_custom_tiling.h
cp op_host/atanh_custom.cpp         AtanhCustom/op_host/atanh_custom.cpp

# 3) 编译
cd AtanhCustom
./build.sh
```

编译产物（kernel binary 路径示例）:
`build/op_kernel/bin/AtanhCustom/kernel/ascend910b/*.bin`

## 调优参数

- `op_host/atanh_custom.cpp` 中 `BLOCK_DIM`（参与计算的 AI Core 数）、`TILE_NUM`（每核 tile 数）。

## 说明

- AscendC 高阶库有内置 `AscendC::Atanh(dst, src, calCount)` 接口，但官方文档约束其
  输入值域为 (-0.99, -0.001) ∪ (0.001, 0.99)，超界结果无效；本实现采用基础 API
  分解（Cast/Adds/Muls/Ln/Sub），覆盖完整定义域 (-1, 1)。
- 非 910B 芯片: 修改 `op_host/atanh_custom.cpp` 中 `AddConfig(...)` 与 msopgen 的 `-c` 参数。
