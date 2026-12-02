# AtanhCustom — AscendC 反正切双曲函数算子

基于 **AscendC（CANN 自定义算子框架）** 实现的 `atanh` 算子。

## 算子规格

| 项目 | 内容 |
|------|------|
| 算子名 | `AtanhCustom` |
| 输入 | `x`: float16, ND, 4 维 `[N4, N3, N2, N1]` |
| 输出 | `y`: float16, ND, 4 维（与输入同 shape） |
| 定义域 | `x ∈ (-1, 1)` |
| 计算公式 | `y = 0.5 * (ln(1 + x) − ln(1 − x))` |

## 目录结构

```
atanh_custom/
├── atanh_custom.json            # 算子原型定义（msopgen 输入）
├── README.md
├── op_host/
│   ├── atanh_custom_tiling.h    # Tiling 数据结构（host/kernel 共用）
│   └── atanh_custom.cpp         # 原型注册、shape/类型推导、Tiling
├── op_kernel/
│   └── atanh_custom.cpp         # AscendC 核函数实现
└── scripts/
    └── test_atanh_custom.py     # NPU 侧功能测试
```

> 推荐：用 msopgen 以本目录的 `atanh_custom.json` 生成完整工程骨架，再用本仓库
> 的 `op_host/`、`op_kernel/` 文件覆盖生成的同名模板文件：

```bash
${INSTALL_DIR}/python/site-packages/bin/msopgen gen \
    -i atanh_custom.json \
    -c ai_core-ascend910b1 \
    -lan cpp \
    -out AtanhCustom
```

## 实现说明

- **数值计算**：AscendC 无内置 atanh 高阶 API，使用 `ln(1+x) − ln(1−x)` 组合实现；
  float16 精度不足，先 `Cast` 上抛 float32 计算，再 `Cast(CAST_RINT)` 下抛回 float16。
- **多核并行**：Host 侧 Tiling 将总元素数按 `BLOCK_DIM = 8` 核均分，每核处理
  `[start, end)` 区间，循环分块（TILE = 4096 元素）搬入 UB 计算。
- **非对齐尾部**：最后一个分块用 `DataCopyParams` 按实际字节数搬运，支持任意 4D shape。
- **4 维约束**：`InferShape` 中校验输入维度数必须为 4。

## 编译与部署（Linux + CANN 环境）

```bash
# 1. 在生成的工程目录中替换 op_host / op_kernel 文件后：
cd AtanhCustom
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
bash build.sh                     # 编译，生成 build_out/

# 2. 部署自定义算子包
cd build_out
chmod +x custom_*.run
./custom_*.run
```

## 测试

```bash
python3 scripts/test_atanh_custom.py
```

## 注意事项

- `AddConfig("ascend910b")` 与 msopgen 的 `-c` 参数需与实际芯片型号一致
  （Atlas A2 系列：ascend910b；其他系列请相应替换）。
- `totalLength` 为 `uint32_t`，支持单次输入最大约 42.9 亿元素；更大输入需扩展为 uint64。
- Windows 本机无 CANN 工具链，编译与运行须在有 Atlas NPU 的 Linux 环境完成。
